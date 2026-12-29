"""VERISCRIBE multimodal architecture: frozen RAD-DINO + projector + KG head + retrieval + LoRA decoder."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

from .gating import ComparisonGateLogitsProcessor, compute_l_cmp
from .utils import detect_mixed_precision, resolve_decoder_info, save_json

logger = logging.getLogger("veriscribe")


class VisualProjector(nn.Module):
    """Project RAD-DINO patch tokens into Q learnable decoder prefix embeddings."""

    def __init__(
        self,
        vision_dim: int,
        decoder_dim: int,
        projector_type: str = "cross_attention",
        num_queries: int = 16,
        num_heads: int = 8,
        dropout: float = 0.1,
        hidden_mult: int = 2,
    ) -> None:
        super().__init__()
        self.projector_type = projector_type
        self.num_queries = int(num_queries)
        self.decoder_dim = int(decoder_dim)

        if projector_type == "cross_attention":
            self.queries = nn.Parameter(torch.randn(1, self.num_queries, vision_dim) * 0.02)
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=vision_dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True,
            )
            self.norm1 = nn.LayerNorm(vision_dim)
            self.norm2 = nn.LayerNorm(vision_dim)
            hidden_dim = vision_dim * hidden_mult
            self.mlp = nn.Sequential(
                nn.Linear(vision_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, decoder_dim),
            )
        elif projector_type == "mlp":
            self.pool_proj = nn.Linear(vision_dim, vision_dim)
            self.mlp = nn.Sequential(
                nn.LayerNorm(vision_dim),
                nn.Linear(vision_dim, vision_dim * hidden_mult),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(vision_dim * hidden_mult, decoder_dim * self.num_queries),
            )
        else:
            raise ValueError(f"Unknown projector_type '{projector_type}'. Use 'cross_attention' or 'mlp'.")

    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        """Map [B, P, D_v] patch tokens to [B, Q, D_dec] prefix embeddings."""
        bsz = patch_tokens.shape[0]
        if self.projector_type == "cross_attention":
            q = self.queries.expand(bsz, -1, -1).to(dtype=patch_tokens.dtype)
            attn_out, _ = self.cross_attn(query=q, key=patch_tokens, value=patch_tokens)
            h = self.norm1(q + attn_out)
            h = self.norm2(h)
            return self.mlp(h)

        pooled = self.pool_proj(patch_tokens.mean(dim=1))
        out = self.mlp(pooled)
        return out.view(bsz, self.num_queries, self.decoder_dim)


class HonestKGHead(nn.Module):
    """Predict knowledge graph entity logits G_pred = f_phi(x) from image embedding only."""

    def __init__(
        self,
        vision_dim: int,
        vocab_size: int,
        decoder_dim: int,
        hidden_dim: int = 512,
        dropout: float = 0.1,
        num_prefix_tokens: int = 4,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.num_prefix_tokens = int(num_prefix_tokens)
        self.decoder_dim = int(decoder_dim)

        self.classifier = nn.Sequential(
            nn.LayerNorm(vision_dim),
            nn.Linear(vision_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, vocab_size),
        )
        self.kg_to_prefix = nn.Sequential(
            nn.Linear(vocab_size, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, decoder_dim * self.num_prefix_tokens),
            nn.LayerNorm(decoder_dim * self.num_prefix_tokens),
        )

    def forward(
        self,
        pooled_image: torch.Tensor,
        override_probs: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (kg_logits [B, V], kg_prefix_tokens [B, K_g, D_dec]).

        `override_probs` is STRICTLY reserved for the diagnostic H4 leakage audit
        (never passed during standard VERISCRIBE training or evaluation).
        """
        logits = self.classifier(pooled_image)
        probs = torch.sigmoid(logits) if override_probs is None else override_probs
        prefix = self.kg_to_prefix(probs.to(dtype=logits.dtype)).view(
            pooled_image.shape[0], self.num_prefix_tokens, self.decoder_dim
        )
        return logits, prefix


class RetrievalMemoryProjector(nn.Module):
    """Project aggregated retrieval memory vector M(x) into decoder prefix tokens."""

    def __init__(
        self,
        report_emb_dim: int,
        decoder_dim: int,
        num_prefix_tokens: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_prefix_tokens = int(num_prefix_tokens)
        self.decoder_dim = int(decoder_dim)
        self.net = nn.Sequential(
            nn.LayerNorm(report_emb_dim),
            nn.Linear(report_emb_dim, decoder_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(decoder_dim, decoder_dim * self.num_prefix_tokens),
            nn.LayerNorm(decoder_dim * self.num_prefix_tokens),
        )

    def forward(self, memory_vec: torch.Tensor) -> torch.Tensor:
        out = self.net(memory_vec)
        return out.view(memory_vec.shape[0], self.num_prefix_tokens, self.decoder_dim)


def _filter_target_modules(model: nn.Module, candidates: Sequence[str]) -> List[str]:
    """Select only LoRA target linear module suffixes actually present in the model."""
    present_suffixes = set()
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            present_suffixes.add(name.split(".")[-1])
    matched = [m for m in candidates if m in present_suffixes]
    if not matched:
        # Safe generic fallback
        matched = [s for s in ("q_proj", "v_proj", "o_proj", "qkv_proj") if s in present_suffixes]
    if not matched:
        raise RuntimeError(f"No matching LoRA target modules found. Available linear leaves: {sorted(present_suffixes)[:20]}")
    return matched


def _load_decoder_backbone(
    model_id: str,
    load_in_4bit: bool,
    compute_dtype: torch.dtype,
    gradient_checkpointing: bool,
    trust_remote_code: bool = False,
) -> Tuple[nn.Module, AutoTokenizer, int]:
    """Load decoder language backbone (MedGemma-4B text model or Phi-3) + tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    bnb_config = None
    if load_in_4bit and torch.cuda.is_available():
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    load_kwargs: Dict[str, Any] = {
        "trust_remote_code": trust_remote_code,
        "torch_dtype": compute_dtype,
        "device_map": "auto" if torch.cuda.is_available() else None,
    }
    if bnb_config is not None:
        load_kwargs["quantization_config"] = bnb_config

    logger.info("Loading decoder backbone: %s (4bit=%s, dtype=%s)", model_id, load_in_4bit, compute_dtype)
    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)

    if load_in_4bit and torch.cuda.is_available():
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=gradient_checkpointing)
    elif gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    hidden_size = getattr(model.config, "hidden_size", None)
    if hidden_size is None and hasattr(model.config, "text_config"):
        hidden_size = model.config.text_config.hidden_size
    if hidden_size is None:
        hidden_size = model.get_input_embeddings().weight.shape[1]

    return model, tokenizer, int(hidden_size)


def build_prompt_text(gate: int, has_prior_text: Optional[str] = None) -> str:
    """Build concise, deterministic radiology generation prompt."""
    if gate == 1:
        prefix = "Task: Generate a chest X-ray radiology report (findings and impression). A prior study IS available."
        if has_prior_text and has_prior_text.strip():
            clean_prior = " ".join(has_prior_text.strip().split())[:600]
            return f"{prefix} Prior summary: {clean_prior}\nReport: "
        return f"{prefix}\nReport: "
    return (
        "Task: Generate a chest X-ray radiology report (findings and impression) "
        "describing ONLY what is visible in the current image. Do NOT compare with any prior study.\nReport: "
    )


class VeriScribeModel(nn.Module):
    """Unified VERISCRIBE model supporting all conditions C0..C5, P0, P5."""

    def __init__(
        self,
        cfg: Dict[str, Any],
        condition_id: str,
        vocab_size: int = 200,
        report_emb_dim: int = 384,
        load_in_4bit: bool = True,
        gradient_checkpointing: bool = True,
        adapter_dir: Optional[str | Path] = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.condition_id = condition_id
        self.decoder_info = resolve_decoder_info(cfg, condition_id)
        self.decoder_model_id = self.decoder_info["model_id"]
        self.decoder_fallback_active = bool(self.decoder_info["decoder_fallback_active"])

        cond_spec = next(c for c in cfg["conditions"] if c["id"] == condition_id)
        self.use_gate = bool(cond_spec["use_gate"])
        self.use_kg = bool(cond_spec["use_kg"])
        self.use_retrieval = bool(cond_spec["use_retrieval"])
        self.vocab_size = int(vocab_size)
        self.report_emb_dim = int(report_emb_dim)

        precision_name, compute_dtype = detect_mixed_precision(cfg)
        self.precision_name = precision_name
        self.compute_dtype = compute_dtype if compute_dtype is not None else torch.float32

        # 1. Frozen RAD-DINO vision encoder
        vision_id = cfg["models"]["image_encoder"]
        logger.info("Loading frozen vision encoder: %s", vision_id)
        self.image_processor = AutoImageProcessor.from_pretrained(vision_id)
        self.vision_encoder = AutoModel.from_pretrained(vision_id)
        for p in self.vision_encoder.parameters():
            p.requires_grad = False
        self.vision_encoder.eval()
        self.vision_dim = int(self.vision_encoder.config.hidden_size)
        if torch.cuda.is_available():
            self.vision_encoder.to("cuda", dtype=self.compute_dtype)

        # 2. Decoder backbone + LoRA
        base_decoder, tokenizer, decoder_dim = _load_decoder_backbone(
            model_id=self.decoder_model_id,
            load_in_4bit=load_in_4bit,
            compute_dtype=self.compute_dtype,
            gradient_checkpointing=gradient_checkpointing,
            trust_remote_code=bool(cfg["models"].get("trust_remote_code", False)),
        )
        self.tokenizer = tokenizer
        self.decoder_dim = decoder_dim

        lora_cfg = cfg["lora"]
        if adapter_dir is not None and (Path(adapter_dir) / "lora").is_dir():
            logger.info("Loading saved LoRA adapter from %s", Path(adapter_dir) / "lora")
            self.decoder = PeftModel.from_pretrained(base_decoder, str(Path(adapter_dir) / "lora"))
        else:
            targets = _filter_target_modules(base_decoder, lora_cfg["target_modules"])
            peft_config = LoraConfig(
                r=int(lora_cfg["r"]),
                lora_alpha=int(lora_cfg["alpha"]),
                lora_dropout=float(lora_cfg["dropout"]),
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=targets,
            )
            self.decoder = get_peft_model(base_decoder, peft_config)

        # 3. Trainable visual projector
        proj_cfg = cfg["projector"]
        self.visual_projector = VisualProjector(
            vision_dim=self.vision_dim,
            decoder_dim=self.decoder_dim,
            projector_type=proj_cfg.get("type", "cross_attention"),
            num_queries=int(proj_cfg.get("num_queries", 16)),
            num_heads=int(proj_cfg.get("num_heads", 8)),
            dropout=float(proj_cfg.get("dropout", 0.1)),
            hidden_mult=int(proj_cfg.get("hidden_mult", 2)),
        )

        # 4. Honest KG head (optional per condition)
        kg_cfg = cfg["kg_head"]
        self.kg_head: Optional[HonestKGHead] = None
        if self.use_kg:
            self.kg_head = HonestKGHead(
                vision_dim=self.vision_dim,
                vocab_size=self.vocab_size,
                decoder_dim=self.decoder_dim,
                hidden_dim=int(kg_cfg.get("hidden_dim", 512)),
                dropout=float(kg_cfg.get("dropout", 0.1)),
                num_prefix_tokens=int(kg_cfg.get("num_prefix_tokens", 4)),
            )

        # 5. Retrieval memory projector (optional per condition)
        ret_cfg = cfg["retrieval"]
        self.memory_projector: Optional[RetrievalMemoryProjector] = None
        if self.use_retrieval:
            self.memory_projector = RetrievalMemoryProjector(
                report_emb_dim=self.report_emb_dim,
                decoder_dim=self.decoder_dim,
                num_prefix_tokens=int(ret_cfg.get("num_prefix_tokens", 4)),
                dropout=0.1,
            )

        # Place trainable non-LoRA modules on decoder embedding device
        self.head_device = self.decoder.get_input_embeddings().weight.device
        self.visual_projector.to(self.head_device)
        if self.kg_head is not None:
            self.kg_head.to(self.head_device)
        if self.memory_projector is not None:
            self.memory_projector.to(self.head_device)

        if adapter_dir is not None and (Path(adapter_dir) / "heads.pt").is_file():
            self.load_heads(Path(adapter_dir) / "heads.pt")

    def count_parameters(self) -> Dict[str, int]:
        """Return trainable and total parameter counts."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        vision_params = sum(p.numel() for p in self.vision_encoder.parameters())
        return {
            "total_params": int(total),
            "trainable_params": int(trainable),
            "frozen_vision_params": int(vision_params),
            "trainable_pct": round(100.0 * trainable / max(total, 1), 4),
        }

    @torch.no_grad()
    def encode_images(self, pixel_values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (patch_tokens [B, P, D_v], pooled_cls [B, D_v]) from frozen RAD-DINO."""
        self.vision_encoder.eval()
        dev = next(self.vision_encoder.parameters()).device
        dtype = next(self.vision_encoder.parameters()).dtype
        out = self.vision_encoder(pixel_values=pixel_values.to(device=dev, dtype=dtype))
        hidden = out.last_hidden_state
        pooled = out.pooler_output if getattr(out, "pooler_output", None) is not None else hidden[:, 0, :]
        patches = hidden[:, 1:, :] if hidden.shape[1] > 1 else hidden
        return patches, pooled

    def _assemble_prefix(
        self,
        patch_tokens: torch.Tensor,
        pooled_image: torch.Tensor,
        memory_vectors: Optional[torch.Tensor] = None,
        zero_visual: bool = False,
        oracle_kg_override: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Assemble multimodal prefix embeddings [B, L_prefix, D_dec] and optional kg_logits."""
        dev = self.head_device
        embed_dtype = self.decoder.get_input_embeddings().weight.dtype

        if zero_visual:
            vis_prefix = torch.zeros(
                (patch_tokens.shape[0], self.visual_projector.num_queries, self.decoder_dim),
                device=dev,
                dtype=embed_dtype,
            )
        else:
            vis_prefix = self.visual_projector(patch_tokens.to(device=dev, dtype=torch.float32)).to(dtype=embed_dtype)

        prefixes = [vis_prefix]
        kg_logits: Optional[torch.Tensor] = None

        if self.kg_head is not None:
            if zero_visual and oracle_kg_override is None:
                kg_logits = torch.zeros((patch_tokens.shape[0], self.vocab_size), device=dev, dtype=torch.float32)
                kg_prefix = torch.zeros(
                    (patch_tokens.shape[0], self.kg_head.num_prefix_tokens, self.decoder_dim),
                    device=dev,
                    dtype=embed_dtype,
                )
            else:
                kg_logits, kg_prefix_f = self.kg_head(
                    pooled_image.to(device=dev, dtype=torch.float32),
                    override_probs=oracle_kg_override.to(device=dev, dtype=torch.float32)
                    if oracle_kg_override is not None
                    else None,
                )
                kg_prefix = kg_prefix_f.to(dtype=embed_dtype)
            prefixes.append(kg_prefix)

        if self.memory_projector is not None:
            if memory_vectors is None:
                mem_prefix = torch.zeros(
                    (patch_tokens.shape[0], self.memory_projector.num_prefix_tokens, self.decoder_dim),
                    device=dev,
                    dtype=embed_dtype,
                )
            else:
                mem_prefix = self.memory_projector(memory_vectors.to(device=dev, dtype=torch.float32)).to(dtype=embed_dtype)
            prefixes.append(mem_prefix)

        return torch.cat(prefixes, dim=1), kg_logits

    def forward_train(
        self,
        pixel_values: torch.Tensor,
        report_input_ids: torch.Tensor,
        report_attention_mask: torch.Tensor,
        gates: torch.Tensor,
        gt_kg: Optional[torch.Tensor] = None,
        memory_vectors: Optional[torch.Tensor] = None,
        banned_token_ids: Optional[Sequence[int]] = None,
        lambda_c: float = 0.0,
        lambda_k: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        """Single-stage training forward computing L = L_CE + lambda_c*(1-g)*L_cmp + lambda_k*L_KG."""
        patches, pooled = self.encode_images(pixel_values)
        prefix_embeds, kg_logits = self._assemble_prefix(
            patch_tokens=patches,
            pooled_image=pooled,
            memory_vectors=memory_vectors,
        )
        bsz, prefix_len, _ = prefix_embeds.shape
        dev = prefix_embeds.device
        embed_layer = self.decoder.get_input_embeddings()

        # Tokenize prompts per gate value
        prompts = [build_prompt_text(int(g.item())) for g in gates]
        prompt_tok = self.tokenizer(prompts, padding=True, return_tensors="pt")
        p_ids = prompt_tok["input_ids"].to(dev)
        p_mask = prompt_tok["attention_mask"].to(dev)
        r_ids = report_input_ids.to(dev)
        r_mask = report_attention_mask.to(dev)

        p_embeds = embed_layer(p_ids)
        r_embeds = embed_layer(r_ids)

        inputs_embeds = torch.cat([prefix_embeds, p_embeds, r_embeds], dim=1)
        prefix_mask = torch.ones((bsz, prefix_len), device=dev, dtype=p_mask.dtype)
        full_attn_mask = torch.cat([prefix_mask, p_mask, r_mask], dim=1)

        # Compute CE loss strictly on report tokens
        labels = torch.full((bsz, prefix_len + p_ids.shape[1] + r_ids.shape[1]), -100, device=dev, dtype=torch.long)
        report_start = prefix_len + p_ids.shape[1]
        masked_r = r_ids.clone()
        masked_r[r_mask == 0] = -100
        labels[:, report_start:] = masked_r

        outputs = self.decoder(inputs_embeds=inputs_embeds, attention_mask=full_attn_mask)
        logits = outputs.logits  # [B, L_total, V]

        # Shift for causal LM
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        loss_ce = F.cross_entropy(
            shift_logits.view(-1, shift_logits.shape[-1]),
            shift_labels.view(-1),
            ignore_index=-100,
        )

        # L_cmp over report prediction positions (weighted by 1 - g)
        if self.use_gate and lambda_c > 0.0 and banned_token_ids:
            rep_logits = logits[:, report_start - 1 : -1, :]
            loss_cmp = compute_l_cmp(
                logits=rep_logits,
                target_mask=r_mask,
                banned_token_ids=banned_token_ids,
                gate_values=gates.to(dev),
            )
        else:
            loss_cmp = loss_ce.new_tensor(0.0)

        # L_KG multi-label BCE over top-N RadGraph entity vocabulary
        if self.use_kg and kg_logits is not None and gt_kg is not None and lambda_k > 0.0:
            loss_kg = F.binary_cross_entropy_with_logits(
                kg_logits.float(),
                gt_kg.to(device=dev, dtype=torch.float32),
            )
        else:
            loss_kg = loss_ce.new_tensor(0.0)

        total_loss = loss_ce + float(lambda_c) * loss_cmp + float(lambda_k) * loss_kg
        return {
            "loss": total_loss,
            "loss_ce": loss_ce.detach(),
            "loss_cmp": loss_cmp.detach(),
            "loss_kg": loss_kg.detach(),
        }

    @torch.no_grad()
    def generate_reports(
        self,
        pixel_values: torch.Tensor,
        gate: int = 0,
        memory_vectors: Optional[torch.Tensor] = None,
        prior_texts: Optional[Sequence[Optional[str]]] = None,
        banned_single_ids: Optional[Sequence[int]] = None,
        phrase_prefix_bans: Optional[Dict[Tuple[int, ...], set]] = None,
        generation_cfg: Optional[Dict[str, Any]] = None,
        zero_visual: bool = False,
        oracle_kg_override: Optional[torch.Tensor] = None,
    ) -> Tuple[List[str], Optional[np.ndarray]]:
        """Run gated autoregressive decoding for a batch of X-ray images."""
        gen_cfg = generation_cfg or self.cfg["generation"]
        patches, pooled = self.encode_images(pixel_values)
        prefix_embeds, kg_logits = self._assemble_prefix(
            patch_tokens=patches,
            pooled_image=pooled,
            memory_vectors=memory_vectors,
            zero_visual=zero_visual,
            oracle_kg_override=oracle_kg_override,
        )
        bsz, prefix_len, _ = prefix_embeds.shape
        dev = prefix_embeds.device
        embed_layer = self.decoder.get_input_embeddings()

        prompts = [
            build_prompt_text(gate, prior_texts[i] if prior_texts is not None else None)
            for i in range(bsz)
        ]
        prompt_tok = self.tokenizer(prompts, padding=True, return_tensors="pt")
        p_ids = prompt_tok["input_ids"].to(dev)
        p_mask = prompt_tok["attention_mask"].to(dev)
        p_embeds = embed_layer(p_ids)

        inputs_embeds = torch.cat([prefix_embeds, p_embeds], dim=1)
        prefix_mask = torch.ones((bsz, prefix_len), device=dev, dtype=p_mask.dtype)
        full_attn_mask = torch.cat([prefix_mask, p_mask], dim=1)

        processors = []
        if self.use_gate and gate == 0 and (banned_single_ids or phrase_prefix_bans):
            processors.append(
                ComparisonGateLogitsProcessor(
                    banned_single_ids=banned_single_ids or [],
                    phrase_prefix_bans=phrase_prefix_bans or {},
                    gate=0,
                    prompt_length=0,
                    block_phrases=bool(gen_cfg.get("block_comparison_phrases_when_g0", True)),
                )
            )

        was_cache = getattr(self.decoder.config, "use_cache", False)
        self.decoder.config.use_cache = True
        try:
            gen_ids = self.decoder.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=full_attn_mask,
                max_new_tokens=int(gen_cfg.get("max_new_tokens", 128)),
                num_beams=int(gen_cfg.get("num_beams", 1)),
                length_penalty=float(gen_cfg.get("length_penalty", 1.0)),
                repetition_penalty=float(gen_cfg.get("repetition_penalty", 1.05)),
                no_repeat_ngram_size=int(gen_cfg.get("no_repeat_ngram_size", 3)),
                do_sample=bool(gen_cfg.get("do_sample", False)),
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                logits_processor=processors if processors else None,
            )
        finally:
            self.decoder.config.use_cache = was_cache

        texts = [t.strip() for t in self.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)]
        kg_probs_np = torch.sigmoid(kg_logits).cpu().numpy() if kg_logits is not None else None
        return texts, kg_probs_np

    def save_trainable(self, output_dir: str | Path, extra_meta: Optional[Dict[str, Any]] = None) -> Path:
        """Save only LoRA adapters, projector/KG/memory heads, and run metadata."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.decoder.save_pretrained(str(out / "lora"))
        heads_state: Dict[str, Any] = {
            "visual_projector": self.visual_projector.state_dict(),
            "kg_head": self.kg_head.state_dict() if self.kg_head is not None else None,
            "memory_projector": self.memory_projector.state_dict() if self.memory_projector is not None else None,
        }
        torch.save(heads_state, out / "heads.pt")
        meta = {
            "condition_id": self.condition_id,
            "decoder_model_id": self.decoder_model_id,
            "decoder_fallback_active": self.decoder_fallback_active,
            "vision_encoder": self.cfg["models"]["image_encoder"],
            "use_gate": self.use_gate,
            "use_kg": self.use_kg,
            "use_retrieval": self.use_retrieval,
            "vocab_size": self.vocab_size,
            "report_emb_dim": self.report_emb_dim,
            "precision": self.precision_name,
            "params": self.count_parameters(),
        }
        if extra_meta:
            meta.update(extra_meta)
        save_json(meta, out / "checkpoint_meta.json")
        return out

    def load_heads(self, heads_path: str | Path) -> None:
        state = torch.load(heads_path, map_location=self.head_device)
        self.visual_projector.load_state_dict(state["visual_projector"])
        if self.kg_head is not None and state.get("kg_head") is not None:
            self.kg_head.load_state_dict(state["kg_head"])
        if self.memory_projector is not None and state.get("memory_projector") is not None:
            self.memory_projector.load_state_dict(state["memory_projector"])
