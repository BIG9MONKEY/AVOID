"""AVOID's item-local attribution, hard-negative mining and training losses."""
import torch
import torch.nn.functional as F
from .attributes import sparse_attention


class AVOIDObjective:
    def __init__(self, model, config, resources, item_ids):
        self.model = model
        self.training_args = config
        self.idx2item = item_ids
        self.item_embeddings = None
        self.loss_fn = torch.nn.CrossEntropyLoss()
        self._init_attr_resources(resources, len(item_ids))

    def _unwrap_model(self):
        return self.model

    def predict(self, output, feedback, device):
        base = self._ranking_predict(output, device)
        penalties = [self._attr_penalty_all_items(
            self._build_attr_distribution_for_sample(output, i, feedback, device), device)
            for i in range(base.size(0))]
        return base - self.training_args['gamma'] * torch.stack(penalties)

    def _init_attr_resources(self, attr_resources: dict, item_num: int):
        self.attr_embeddings = F.normalize(attr_resources['attr_embeddings'].float(), p=2, dim=-1)
        self.attr_texts = attr_resources['attr_texts']
        self.item_attr_indices = attr_resources['item_attr_indices']
        self.item_attr_unique_indices = attr_resources.get('item_attr_unique_indices', attr_resources['item_attr_indices'])
        self.item_attr_texts = attr_resources['item_attr_texts']
        self.item_attr_unique_texts = attr_resources.get('item_attr_unique_texts', attr_resources['item_attr_texts'])

        self.attr_to_items = [[] for _ in range(len(self.attr_texts))]
        for item_idx, attr_ids in enumerate(self.item_attr_unique_indices[:item_num]):
            for attr_id in attr_ids:
                self.attr_to_items[attr_id].append(item_idx)

    def _attr_stats_template(self):
        return {
            'samples': 0,
            'samples_with_dislike': 0,
            'samples_with_attr_distribution': 0,
            'samples_with_attr_negative': 0,
            'skipped_no_dislike': 0,
            'skipped_no_attr': 0,
            'skipped_no_candidate': 0,
            'attr_loss_sum': 0.0,
        }

    @staticmethod
    def _decode_id_row(row):
        if isinstance(row, torch.Tensor):
            row = row.detach().cpu().tolist()
        return [int(item_id) for item_id in row if int(item_id) >= 0]

    def _item_attr_bag(self, item_id: int):
        if item_id < 0 or item_id >= len(self.item_attr_indices):
            return []
        return self.item_attr_indices[item_id]

    def _item_attr_set(self, item_id: int):
        if item_id < 0 or item_id >= len(self.item_attr_unique_indices):
            return []
        return self.item_attr_unique_indices[item_id]

    def _liked_attr_union_ids(self, like_ids):
        liked_attr_ids = []
        for like_id in like_ids:
            liked_attr_ids.extend(self._item_attr_set(like_id))
        return list(dict.fromkeys(liked_attr_ids))

    def _build_attr_distribution_for_sample(self, output_u, sample_idx, batch_feedback, device):
        dislike_ids = self._decode_id_row(batch_feedback['dislike_ids'][sample_idx])
        if not dislike_ids:
            return None

        like_ids = self._decode_id_row(batch_feedback['like_ids'][sample_idx])
        model_ref = self._unwrap_model()
        attr_embedding_table = self.attr_embeddings.to(device)
        collected_attr_ids = []
        collected_weights = []

        conv_embedding = output_u['conv_embedding'][sample_idx:sample_idx + 1]
        attr_conv_embedding = conv_embedding
        dislike_embedding = output_u['dislike_embedding'][sample_idx:sample_idx + 1]
        like_embedding = output_u.get('like_embedding', None)
        like_embedding = None if like_embedding is None else like_embedding[sample_idx:sample_idx + 1]
        q_pos, q_neg = model_ref.build_conditioned_queries(attr_conv_embedding, like_embedding, dislike_embedding)
        q_pos = q_pos.squeeze(0) if q_pos is not None else None
        q_neg = q_neg.squeeze(0)

        liked_attr_union = self._liked_attr_union_ids(like_ids)
        pos_attr_emb = None
        if liked_attr_union:
            liked_attr_ids = torch.tensor(liked_attr_union, dtype=torch.long, device=device)
            pos_attr_emb = attr_embedding_table[liked_attr_ids]
            pos_logits = (q_pos.float() @ pos_attr_emb.float().T) / (pos_attr_emb.size(-1) ** 0.5)
            beta = sparse_attention(pos_logits, dim=-1)
            pos_slots = beta.float() @ pos_attr_emb.float()
            pos_slots = F.normalize(pos_slots, p=2, dim=-1)
        else:
            pos_slots = None

        attribute_groups = []
        for dislike_id in dislike_ids:
            item_attrs = self._item_attr_bag(dislike_id)
            if item_attrs:
                attribute_groups.append(item_attrs)

        for attr_ids in attribute_groups:
            attr_ids_tensor = torch.tensor(attr_ids, dtype=torch.long, device=device)
            attr_emb = attr_embedding_table[attr_ids_tensor]
            neg_logits = (q_neg.float() @ attr_emb.float().T) / (attr_emb.size(-1) ** 0.5)
            alpha = sparse_attention(neg_logits, dim=-1)
            neg_slots = alpha.float() @ attr_emb.float()
            gate_logits = model_ref.negative_slot_gates(
                neg_slots.unsqueeze(0),
                attr_conv_embedding,
                dislike_embedding,
            ).squeeze(0)

            if pos_slots is not None and pos_slots.numel() > 0:
                neg_slots_norm = F.normalize(neg_slots.float(), p=2, dim=-1)
                suppression = (neg_slots_norm @ pos_slots.T).max(dim=-1).values
                gate_logits = gate_logits - self.training_args['lambda_p'] * suppression

            omega = torch.softmax(gate_logits.float(), dim=-1)
            pi = (omega.unsqueeze(-1) * alpha.float()).sum(dim=0)
            pi = pi / pi.sum().clamp_min(1e-12)

            collected_attr_ids.append(attr_ids_tensor)
            collected_weights.append(pi)

        if not collected_attr_ids:
            return None

        attr_ids = torch.cat(collected_attr_ids, dim=0)
        weights = torch.cat(collected_weights, dim=0)
        unique_attr_ids, inverse = torch.unique(attr_ids, sorted=False, return_inverse=True)
        unique_weights = torch.zeros(unique_attr_ids.size(0), device=device, dtype=weights.dtype)
        unique_weights.scatter_add_(0, inverse, weights)
        unique_weights = unique_weights / unique_weights.sum().clamp_min(1e-12)
        attr_emb = attr_embedding_table[unique_attr_ids]
        r_neg = F.normalize(unique_weights.float() @ attr_emb.float(), p=2, dim=-1)
        return {
            'attr_ids': unique_attr_ids,
            'weights': unique_weights.float(),
            'r_neg': r_neg.float(),
        }

    def _top_attr_offsets(self, attr_distribution, top_m):
        weights = attr_distribution['weights']
        top_m = min(top_m, weights.numel())
        if top_m <= 0:
            return []
        return weights.topk(k=top_m).indices.detach().cpu().tolist()

    def _attr_penalty_all_items(self, attr_distribution, device):
        item_num = len(self.item_attr_indices)
        penalty = torch.zeros(item_num, device=device, dtype=torch.float32)
        if attr_distribution is None:
            return penalty

        attr_ids = attr_distribution['attr_ids'].detach().cpu().tolist()
        attr_emb = self.attr_embeddings.to(device)[attr_distribution['attr_ids']]
        attr_sim = attr_emb.float() @ attr_distribution['r_neg'].float()
        attr_values = attr_distribution['weights'].float() * attr_sim.float()

        for offset, attr_id in enumerate(attr_ids):
            item_ids = self.attr_to_items[attr_id]
            if not item_ids:
                continue
            item_tensor = torch.tensor(item_ids, dtype=torch.long, device=device)
            penalty[item_tensor] += attr_values[offset]
        return penalty

    def _attr_penalty_for_item_ids(self, attr_distribution, item_ids, device):
        if attr_distribution is None:
            return torch.zeros(len(item_ids), device=device, dtype=torch.float32)

        q_map = {
            int(attr_id): attr_distribution['weights'][offset]
            for offset, attr_id in enumerate(attr_distribution['attr_ids'].detach().cpu().tolist())
        }
        penalty_values = []
        r_neg = attr_distribution['r_neg'].float()
        attr_embedding_table = self.attr_embeddings.to(device)
        for item_id in item_ids:
            value = torch.tensor(0.0, device=device)
            for attr_id in self._item_attr_set(int(item_id)):
                weight = q_map.get(attr_id)
                if weight is None:
                    continue
                attr_sim = attr_embedding_table[attr_id].float() @ r_neg
                value = value + weight.to(device) * attr_sim
            penalty_values.append(value)
        if not penalty_values:
            return torch.zeros(0, device=device, dtype=torch.float32)
        return torch.stack(penalty_values)

    def _sample_attr_hard_negative(self, output_u, sample_idx, attr_distribution, excluded_ids, device):
        if attr_distribution is None:
            return None

        top_m = min(self.training_args['top_attr_m'], attr_distribution['weights'].numel())
        if top_m <= 0:
            return None

        top_offsets = self._top_attr_offsets(attr_distribution, top_m)
        top_attr_ids = [
            int(attr_distribution['attr_ids'][offset].detach().cpu().item())
            for offset in top_offsets
        ]
        candidate_ids = []
        seen_items = set()
        for attr_id in top_attr_ids:
            for item_id in self.attr_to_items[attr_id]:
                if item_id in seen_items or item_id in excluded_ids:
                    continue
                seen_items.add(item_id)
                candidate_ids.append(item_id)

        if not candidate_ids:
            return None

        candidate_tensor = torch.tensor(candidate_ids, dtype=torch.long, device=device)
        hard_pool_size = min(self.training_args['attr_hard_pool_size'], candidate_tensor.numel())
        sample_output = {
            key: (value[sample_idx:sample_idx + 1] if value is not None else None)
            for key, value in output_u.items()
        }
        candidate_embeddings = self.item_embeddings[candidate_tensor.detach().cpu()].to(device).unsqueeze(0)
        candidate_scores = self._compute_scores(sample_output, candidate_embeddings, device).squeeze(0)
        hardest_offsets = candidate_scores.topk(k=hard_pool_size).indices
        hardest_ids = candidate_tensor[hardest_offsets]
        choice = torch.randint(hardest_ids.numel(), (1,), device=device)
        return int(hardest_ids[choice].item())

    def _attr_negative_loss(self, output_u, batch_gt_id, batch_feedback, device):
        zero = torch.tensor(0.0, device=device)
        stats = self._attr_stats_template()

        batch_gt_tensor = torch.tensor(batch_gt_id, dtype=torch.long)
        positive_embeddings = self.item_embeddings[batch_gt_tensor].to(device).unsqueeze(1)
        positive_scores = self._compute_scores(output_u, positive_embeddings, device).squeeze(1)

        losses = []
        for sample_idx, positive_id in enumerate(batch_gt_id):
            stats['samples'] += 1
            dislike_ids = self._decode_id_row(batch_feedback['dislike_ids'][sample_idx])
            if not dislike_ids:
                stats['skipped_no_dislike'] += 1
                continue
            stats['samples_with_dislike'] += 1

            attr_distribution = self._build_attr_distribution_for_sample(output_u, sample_idx, batch_feedback, device)
            if attr_distribution is None:
                stats['skipped_no_attr'] += 1
                continue
            stats['samples_with_attr_distribution'] += 1

            excluded_ids = {int(positive_id)}
            for key in ('like_ids', 'dislike_ids', 'unsure_ids'):
                excluded_ids.update(self._decode_id_row(batch_feedback[key][sample_idx]))
            hard_negative_id = self._sample_attr_hard_negative(
                output_u,
                sample_idx,
                attr_distribution,
                excluded_ids,
                device,
            )
            if hard_negative_id is None:
                stats['skipped_no_candidate'] += 1
                continue

            hard_embedding = self.item_embeddings[hard_negative_id].to(device).view(1, 1, -1)
            sample_output = {
                key: (value[sample_idx:sample_idx + 1] if value is not None else None)
                for key, value in output_u.items()
            }
            hard_score = self._compute_scores(sample_output, hard_embedding, device).squeeze()
            attr_penalty = self._attr_penalty_for_item_ids(attr_distribution, [hard_negative_id], device).squeeze()
            hard_score_adjusted = hard_score - self.training_args['gamma'] * attr_penalty
            loss = torch.relu(self.training_args['margin_attr'] - positive_scores[sample_idx] + hard_score_adjusted)
            losses.append(loss)
            stats['samples_with_attr_negative'] += 1

        if not losses:
            return zero, stats
        loss = torch.stack(losses).mean()
        stats['attr_loss_sum'] = float(loss.detach().cpu().item())
        return loss, stats

    def _compute_scores(self, output_u, batch_item, device):
        rep_u_conv = output_u["conv_embedding"]  # (batch_size, hidden_size)
        model_ref = self._unwrap_model()

        total_score = torch.zeros(rep_u_conv.size(0), batch_item.size(1), device=device, dtype=torch.float32)
        if 'c' in self.training_args['query_used_info']:
            total_score += torch.bmm(rep_u_conv.float().unsqueeze(1), batch_item.float().permute(0, 2, 1)).squeeze(1)
        if 'l' in self.training_args['query_used_info']:
            rep_u_like = output_u["like_embedding"]  # (batch_size, hidden_size)
            total_score += model_ref.alpha * torch.bmm(rep_u_like.float().unsqueeze(1), batch_item.float().permute(0, 2, 1)).squeeze(1)
        if 'd' in self.training_args['query_used_info']:
            rep_u_dislike = output_u["dislike_embedding"]
            total_score -= model_ref.beta * torch.bmm(rep_u_dislike.float().unsqueeze(1), batch_item.float().permute(0, 2, 1)).squeeze(
                1)
        return total_score

    def _ranking_loss(self, output_u, batch_item, batch_label, device):
        total_score = self._compute_scores(output_u, batch_item, device) / self.training_args['temp']
        loss = self.loss_fn(total_score, batch_label)
        return loss

    def _ranking_predict(self, output_u, device):
        rep_u_conv = output_u["conv_embedding"]  # (batch_size, hidden_size)
        similarity_scores = torch.zeros(rep_u_conv.size(0), self.item_embeddings.size(0)).to(device)
        item_embeddings = self.item_embeddings.to(device)
        model_ref = self._unwrap_model()
        if 'c' in self.training_args['query_used_info']:
            similarity_scores += (rep_u_conv @ item_embeddings.T)
        if 'l' in self.training_args['query_used_info']:
            rep_u_like = output_u["like_embedding"]
            similarity_scores += model_ref.alpha * (rep_u_like @ item_embeddings.T)
        if 'd' in self.training_args['query_used_info']:
            rep_u_dislike = output_u["dislike_embedding"]
            similarity_scores -= model_ref.beta * (rep_u_dislike @ item_embeddings.T)
        return similarity_scores

    def _gather_item_embeddings(self, item_ids, device):
        if item_ids.numel() == 0:
            return None

        clamped_item_ids = item_ids.clamp(min=0).cpu()
        gathered = self.item_embeddings[clamped_item_ids.view(-1)]
        return gathered.view(*clamped_item_ids.shape, -1).to(device)

    def _feedback_loss(self, output_u, batch_gt_id, batch_feedback, device):
        zero = torch.tensor(0.0, device=device)
        batch_gt_tensor = torch.tensor(batch_gt_id, dtype=torch.long)
        positive_embeddings = self.item_embeddings[batch_gt_tensor].to(device).unsqueeze(1)
        positive_scores = self._compute_scores(output_u, positive_embeddings, device).squeeze(1)

        dislike_ids = batch_feedback['dislike_ids']
        dislike_weights = batch_feedback['dislike_weights'].to(device)
        dislike_mask = dislike_ids.ge(0)
        dislike_loss = zero
        dislike_scores = None

        if dislike_ids.numel() > 0 and dislike_mask.any():
            dislike_embeddings = self._gather_item_embeddings(dislike_ids, device)
            dislike_scores = self._compute_scores(output_u, dislike_embeddings, device)
            dislike_margin = self.training_args['margin_dislike']
            dislike_terms = torch.relu(dislike_margin - positive_scores.unsqueeze(1) + dislike_scores)
            dislike_terms = dislike_terms * dislike_mask.float().to(device) * dislike_weights
            dislike_denom = (dislike_mask.float().to(device) * dislike_weights).sum().clamp_min(1.0)
            dislike_loss = dislike_terms.sum() / dislike_denom

        unsure_ids = batch_feedback['unsure_ids']
        unsure_weights = batch_feedback['unsure_weights'].to(device)
        unsure_mask = unsure_ids.ge(0)
        unsure_loss = zero

        if unsure_ids.numel() > 0 and unsure_mask.any():
            unsure_embeddings = self._gather_item_embeddings(unsure_ids, device)
            unsure_scores = self._compute_scores(output_u, unsure_embeddings, device)

            positive_unsure_margin = self.training_args['margin_positive_unsure']
            positive_unsure_terms = torch.relu(positive_unsure_margin - positive_scores.unsqueeze(1) + unsure_scores)
            positive_unsure_terms = positive_unsure_terms * unsure_mask.float().to(device) * unsure_weights
            positive_unsure_denom = (unsure_mask.float().to(device) * unsure_weights).sum().clamp_min(1.0)
            unsure_loss = positive_unsure_terms.sum() / positive_unsure_denom

            if dislike_scores is not None and dislike_mask.any():
                unsure_dislike_margin = self.training_args['margin_unsure_dislike']
                pair_mask = unsure_mask.unsqueeze(2) & dislike_mask.unsqueeze(1)
                pair_weights = unsure_weights.unsqueeze(2) * dislike_weights.unsqueeze(1)
                pair_terms = torch.relu(
                    unsure_dislike_margin - unsure_scores.unsqueeze(2) + dislike_scores.unsqueeze(1)
                )
                pair_terms = pair_terms * pair_mask.float().to(device) * pair_weights
                pair_denom = (pair_mask.float().to(device) * pair_weights).sum().clamp_min(1.0)
                unsure_loss = unsure_loss + (pair_terms.sum() / pair_denom)

        return dislike_loss, unsure_loss
