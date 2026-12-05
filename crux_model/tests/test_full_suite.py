"""
Comprehensive Unit & End-to-End Verification Suite for `급소 (CRUX)`.

Verifies:
1. Zero-LLM & Zero-Domain-Leak static/runtime enforcement
2. All 4 preset configs (`tiny`, `base_120m`, `large_450m`, `xl_1b`) + UTF-8 Korean/English + dynamic hypernetwork differentiation
3. Exact parameter DDP-readiness (ZERO unused gradients across all 4 organs!) + numerical stability
4. Loss & Stage-3 GRPO reward math unit invariants
5. Real end-to-end 3-stage training, checkpoint resume, 7-pillar evaluation, precedent retrieval,
   Korean+English UTF-8 bottleneck span extraction, and Anti-Ego Translator fidelity on ACTUAL Parquets!
"""

from __future__ import annotations

import os
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch

from crux_model.config import load_config
from crux_model.data.byte_codec import (
    decode_byte_spans,
    encode_utf8_bytes,
    inject_adversarial_hype,
)
from crux_model.data.streaming_dataset import (
    CruxStreamingItemDataset,
    CruxStreamingTwinDataset,
)
from crux_model.eval.evaluator import CruxEvaluator
from crux_model.inference.planner import CruxPlanner
from crux_model.inference.retrieval import PrecedentIndex
from crux_model.losses.crux_losses import CruxLossEngine, compute_crux_grpo_loss
from crux_model.models.crux_brain import CruxBrain
from crux_model.train.checkpoint import load_checkpoint, save_checkpoint
from crux_model.train.distributed import DistState
from crux_model.train.engine import CruxTrainer
from crux_model.translator.raon_translator import (
    render_deterministic_report,
    verify_translation_fidelity,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FINAL_DATA = REPO_ROOT.parent / "crux_data" / "final"


def test_01_static_zero_llm_and_zero_leak():
    banned_patterns = [
        re.compile(r"^\s*(?:import|from)\s+openai\b", re.M),
        re.compile(r"^\s*(?:import|from)\s+anthropic\b", re.M),
        re.compile(r"^\s*(?:import|from)\s+transformers\b", re.M),
        re.compile(r"^\s*(?:import|from)\s+vllm\b", re.M),
        re.compile(r"^\s*(?:import|from)\s+litellm\b", re.M),
        re.compile(r"^\s*(?:import|from)\s+ollama\b", re.M),
        re.compile(r"^\s*(?:import|from)\s+tiktoken\b", re.M),
        re.compile(r"^\s*(?:import|from)\s+sentencepiece\b", re.M),
    ]
    scanned = 0
    for py_file in (REPO_ROOT / "crux_model").rglob("*.py"):
        if "translator" in py_file.parts:
            continue
        txt = py_file.read_text(encoding="utf-8")
        for pat in banned_patterns:
            assert not pat.search(txt), f"Forbidden LLM import `{pat.pattern}` found in {py_file}"
        scanned += 1

    for col in CruxStreamingItemDataset.MODEL_COLUMNS:
        assert not col.startswith("_audit_") and col not in ("domain", "source")
    for col in CruxStreamingTwinDataset.MODEL_COLUMNS:
        assert not col.startswith("_audit_") and col not in ("domain", "source")
    print(f"[PASS 1] Zero-LLM & Zero-Domain-Leak check passed across {scanned} files.", flush=True)


def test_02_all_presets_meta_params_and_dynamic_operators():
    expected_ranges = {
        "crux_tiny_debug": (3e6, 15e6),
        "crux_t4_55m": (35e6, 85e6),
        "crux_a100_55m": (35e6, 85e6),
        "crux_t4_130m": (90e6, 160e6),
        "crux_base_120m": (90e6, 160e6),
        "crux_large_450m": (350e6, 550e6),
        "crux_xl_1b": (850e6, 1250e6),
    }
    for name, (lo, hi) in expected_ranges.items():
        cfg = load_config(REPO_ROOT / "configs" / f"{name}.yaml")
        with torch.device("meta"):
            m = CruxBrain(cfg.model)
        tot = m.count_parameters()["total"]
        assert lo <= tot <= hi, f"{name} param count {tot:,} outside expected [{lo:,}, {hi:,}]"
        if name.startswith("crux_t4_"):
            assert cfg.train.precision == "fp16"
            assert cfg.model.grad_checkpointing is True
        if name.startswith("crux_a100_"):
            assert cfg.train.precision == "bf16"
            assert cfg.model.grad_checkpointing is False
            assert cfg.model.backprop_last_k == cfg.model.eq_steps_train
        if name == "crux_t4_130m":
            assert cfg.train.ema_on_cpu is True
        print(f"  Preset {name:18s}: {tot / 1e6:7.2f}M params", flush=True)

    # Test real tiny forward on distinct Korean & English boards -> verify dynamic hypernetwork & bounds
    cfg = load_config(REPO_ROOT / "configs" / "crux_tiny_debug.yaml")
    model = CruxBrain(cfg.model).eval()

    txt_a_b = "기존 한국 핀테크 앱들은 화면 20개에 대출/주식/쇼핑/광고를 다 구겨넣어 사용자 이탈이 심하다."
    txt_a_p = "모든 쇼핑·광고·피드 탭을 삭제하고 오직 3초 원터치 정산 기능만 남겼다."
    txt_b_b = "Transformer language models suffer quadratic KV-cache memory explosion at 128k context lengths."
    txt_b_p = "Introduce block-sparse state-space compression reducing KV footprint by 78% with zero perplexity regression."

    ba, ma = encode_utf8_bytes(txt_a_b, cfg.data.max_baseline_bytes)
    pa, mpa = encode_utf8_bytes(txt_a_p, cfg.data.max_proposal_bytes)
    bb, mb = encode_utf8_bytes(txt_b_b, cfg.data.max_baseline_bytes)
    pb, mpb = encode_utf8_bytes(txt_b_p, cfg.data.max_proposal_bytes)

    batch = {
        "baseline_bytes": torch.from_numpy(np.stack([ba, bb])),
        "baseline_mask": torch.from_numpy(np.stack([ma, mb])),
        "proposal_bytes": torch.from_numpy(np.stack([pa, pb])),
        "proposal_mask": torch.from_numpy(np.stack([mpa, mpb])),
    }
    with torch.no_grad():
        out = model.forward_pair(
            batch["baseline_bytes"],
            batch["baseline_mask"],
            batch["proposal_bytes"],
            batch["proposal_mask"],
            struct_channels=None,
            scalars=None,
        )
    preds = out["preds"]
    assert torch.isfinite(preds).all()
    assert (preds[:, [0, 2, 3]] >= 0.0).all() and (preds[:, [0, 2, 3]] <= 1.0).all()
    assert (preds[:, 1] >= -1.0).all() and (preds[:, 1] <= 1.0).all()
    delta_rms = out["delta"].float().pow(2).mean(dim=-1).sqrt()
    assert (delta_rms - 1.0).abs().max().item() < 1e-3, f"delta must stay unit-RMS, got {delta_rms.tolist()}"

    sig = out["hyper_signature"]
    sig_diff = float((sig[0] - sig[1]).norm().item())
    assert sig_diff > 1e-2, f"Dynamic hyper-controller signature barely differed: {sig_diff}"

    # Verify UTF-8 multibyte span decoding preserves valid Hangul characters
    spans = decode_byte_spans(
        txt_a_b,
        out["byte_bottleneck_board"][0].cpu().numpy(),
        max_len=cfg.data.max_baseline_bytes,
        top_k=3,
    )
    assert len(spans) >= 1 and all(isinstance(s["text"], str) and len(s["text"]) > 0 for s in spans)
    for sp in spans:
        sp["text"].encode("utf-8", errors="strict")

    # Verify fast causal SDPA (key_mask=None) matches explicit right-pad causal mask on all valid tokens
    from crux_model.models.layers import QKNormMultiHeadAttention

    attn_test = QKNormMultiHeadAttention(64, n_heads=4, dropout=0.0, use_rope=True).eval()
    x_test = torch.randn(2, 24, 64)
    right_pad_mask = torch.zeros((2, 24), dtype=torch.bool)
    right_pad_mask[0, :15] = True
    right_pad_mask[1, :19] = True
    with torch.no_grad():
        y_fast = attn_test(x_test, key_mask=None, is_causal=True)
        y_masked = attn_test(x_test, key_mask=right_pad_mask, is_causal=True)
    max_diff_0 = float((y_fast[0, :15] - y_masked[0, :15]).abs().max().item())
    max_diff_1 = float((y_fast[1, :19] - y_masked[1, :19]).abs().max().item())
    assert max(max_diff_0, max_diff_1) < 1e-5, f"Causal SDPA mismatch: {max_diff_0}, {max_diff_1}"

    print(f"[PASS 2] Presets, bounds, UTF-8 Korean decode, causal SDPA equivalence, and hyper-op divergence (diff={sig_diff:.3f}) verified.", flush=True)


def test_03_full_ddp_grad_flow_and_losses():
    cfg = load_config(REPO_ROOT / "configs" / "crux_tiny_debug.yaml")
    model = CruxBrain(cfg.model).train()
    loss_eng = CruxLossEngine(cfg.loss)

    B = 3
    Lb, Lp = 64, 96
    rng = np.random.default_rng(7)
    b_ids, b_m, p_ids, p_m, hp_ids, hp_m = [], [], [], [], [], []
    for i in range(B):
        bi, bm = encode_utf8_bytes(f"Baseline market saturated scenario #{i} with high acquisition cost", Lb)
        pi, pm = encode_utf8_bytes(f"Focused surgical pivot #{i} cutting onboarding from 12 steps to 1", Lp)
        h_txt = inject_adversarial_hype(f"Focused surgical pivot #{i}", rng=rng, num_phrases=3)
        hi, hm = encode_utf8_bytes(h_txt, Lp)
        b_ids.append(bi); b_m.append(bm)
        p_ids.append(pi); p_m.append(pm)
        hp_ids.append(hi); hp_m.append(hm)

    item_b = {
        "baseline_bytes": torch.from_numpy(np.stack(b_ids)),
        "baseline_mask": torch.from_numpy(np.stack(b_m)),
        "proposal_bytes": torch.from_numpy(np.stack(p_ids)),
        "proposal_mask": torch.from_numpy(np.stack(p_m)),
        "hype_proposal_bytes": torch.from_numpy(np.stack(hp_ids)),
        "hype_proposal_mask": torch.from_numpy(np.stack(hp_m)),
        "struct_channels": torch.randn(B, 3, cfg.model.struct_dim),
        "scalars": torch.rand(B, 3),
        # Include NEGATIVE disruption to verify [-1, 1] gradient flow
        "targets": torch.tensor([
            [0.12, -0.85, 0.15, 0.10],
            [0.82,  0.64, 0.88, 0.80],
            [0.45, -0.10, 0.50, 0.42],
        ], dtype=torch.float32),
        "outcome_bucket": torch.tensor([0, 2, 1], dtype=torch.long),
        "sample_weight": torch.tensor([1.0, 2.0, 1.0], dtype=torch.float32),
    }

    twin_b = {
        "baseline_bytes": item_b["baseline_bytes"][:2],
        "baseline_mask": item_b["baseline_mask"][:2],
        "winner_bytes": item_b["proposal_bytes"][:2],
        "winner_mask": item_b["proposal_mask"][:2],
        "loser_bytes": item_b["hype_proposal_bytes"][:2],
        "loser_mask": item_b["hype_proposal_mask"][:2],
        "winner_diff_vec": torch.randn(2, cfg.model.struct_dim),
        "loser_diff_vec": torch.randn(2, cfg.model.struct_dim),
        "winner_targets": torch.tensor([[0.85, 0.72, 0.90, 0.84], [0.78, 0.45, 0.80, 0.75]]),
        "loser_targets": torch.tensor([[0.10, -0.70, 0.20, 0.12], [0.15, -0.60, 0.25, 0.18]]),
        "surface_similarity": torch.tensor([0.72, 0.51]),
        "score_gap": torch.tensor([0.72, 0.57]),
        "pair_weight": torch.tensor([2.0, 1.0]),
    }

    model.zero_grad(set_to_none=True)
    j_out = model(item_b, mode="joint", compute_flow=True, compute_hype=True, twin_batch=twin_b)
    l_item = loss_eng.compute_item_loss(j_out["item"], item_b)
    l_twin = loss_eng.compute_twin_loss(j_out["twin"], twin_b)
    total = l_item["total"] + l_twin["total"]
    assert torch.isfinite(total)
    total.backward()

    unused_params = []
    for name, p in model.named_parameters():
        if p.requires_grad:
            if p.grad is None:
                unused_params.append(name)
            else:
                assert torch.isfinite(p.grad).all(), f"Non-finite gradient in {name}"
    assert not unused_params, f"DDP unsafe unused parameters found: {unused_params}"

    # Verify loss behavior invariants
    # 1. Twin ranking decreases when E_win < E_lose vs E_win > E_lose
    e_hi = torch.tensor([1.0, 1.0])
    e_lo = torch.tensor([-1.0, -1.0])
    dummy_t = {
        "win": {"energy": e_lo, "preds": twin_b["winner_targets"], "diff_pred": twin_b["winner_diff_vec"]},
        "lose": {"energy": e_hi, "preds": twin_b["loser_targets"], "diff_pred": twin_b["loser_diff_vec"]},
    }
    dummy_rev = {
        "win": {"energy": e_hi, "preds": twin_b["winner_targets"], "diff_pred": twin_b["winner_diff_vec"]},
        "lose": {"energy": e_lo, "preds": twin_b["loser_targets"], "diff_pred": twin_b["loser_diff_vec"]},
    }
    assert loss_eng.compute_twin_loss(dummy_t, twin_b)["twin_rank"] < loss_eng.compute_twin_loss(dummy_rev, twin_b)["twin_rank"]

    # 2. GRPO updates ONLY flow_gen while ref_flow & reward_world remain completely untouched
    import copy
    for sub in (model.encoder, model.core, model.world):
        for p in sub.parameters():
            p.requires_grad_(False)
    ref_flow = copy.deepcopy(model.flow_gen).eval()
    for p in ref_flow.parameters():
        p.requires_grad_(False)
    world_snap = {k: v.clone() for k, v in model.world.state_dict().items()}

    model.zero_grad(set_to_none=True)
    grpo = compute_crux_grpo_loss(
        policy_flow=model.flow_gen,
        ref_flow=ref_flow,
        reward_world=model.world,
        z_board=j_out["item"]["z_board"].detach(),
        loss_cfg=cfg.loss,
    )
    grpo["total"].backward()
    flow_grads = [p.grad.abs().sum().item() for p in model.flow_gen.parameters() if p.grad is not None]
    assert sum(flow_grads) > 0.0
    for k, v in model.world.state_dict().items():
        assert torch.equal(v, world_snap[k]), f"Reward world changed during GRPO: {k}"

    # 3. Verify encoder + equilibrium grad_checkpointing=True preserves 100% parameter gradient flow
    cfg_gc = load_config(REPO_ROOT / "configs" / "crux_tiny_debug.yaml")
    cfg_gc.model.grad_checkpointing = True
    model_gc = CruxBrain(cfg_gc.model).train()
    model_gc.zero_grad(set_to_none=True)
    j_gc = model_gc(item_b, mode="joint", compute_flow=True, compute_hype=True, twin_batch=twin_b)
    tot_gc = loss_eng.compute_item_loss(j_gc["item"], item_b)["total"] + loss_eng.compute_twin_loss(j_gc["twin"], twin_b)["total"]
    assert torch.isfinite(tot_gc)
    tot_gc.backward()
    unused_gc = [n for n, p in model_gc.named_parameters() if p.requires_grad and p.grad is None]
    assert not unused_gc, f"Unused params under grad_checkpointing=True: {unused_gc}"
    for n, p in model_gc.named_parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad under grad_checkpointing=True in {n}"

    print("[PASS 3] Full DDP 100%-parameter gradient flow (incl. grad_checkpointing), zero unused grads, and GRPO isolation verified.", flush=True)


def test_04_real_parquet_end_to_end_pipeline():
    assert (FINAL_DATA / "crux_items_train.parquet").exists(), "Missing CRUX training Parquets!"

    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "smoke_run"
        cfg = load_config(REPO_ROOT / "configs" / "crux_tiny_debug.yaml")
        cfg.model.grad_checkpointing = True
        cfg.train.ema_on_cpu = True
        cfg.train.output_dir = str(run_dir)
        cfg.train.val_max_batches = 2
        cfg.train.eval_max_batches = 2
        cfg.train.stage1.eval_interval = 3
        cfg.train.stage1.save_interval = 3
        cfg.train.stage2.eval_interval = 2
        cfg.train.stage2.save_interval = 2
        cfg.train.stage3.eval_interval = 2
        cfg.train.stage3.save_interval = 2

        dist_state = DistState(device=torch.device("cpu"))
        trainer = CruxTrainer(cfg, dist_state=dist_state, output_dir=run_dir)
        assert trainer.ema is not None and next(trainer.ema.module.parameters()).device.type == "cpu"
        test_report = trainer.fit(stage="all", max_steps=3)

        assert test_report and test_report["n_items"] > 0 and test_report["n_twins"] > 0
        for ax, vals in test_report["axes"].items():
            assert all(np.isfinite(float(v)) for v in vals.values()), f"Non-finite eval axis {ax}: {vals}"

        ckpt_path = run_dir / "ckpt_final.pt"
        assert ckpt_path.exists()

        # Verify exact weight + global_step checkpoint reload
        fresh = CruxBrain(cfg.model)
        meta = load_checkpoint(ckpt_path, fresh, map_location="cpu")
        assert meta["global_step"] == trainer.global_step
        for (k1, v1), (k2, v2) in zip(trainer.raw_model.state_dict().items(), fresh.state_dict().items()):
            assert k1 == k2 and torch.equal(v1, v2)

        # Verify colab_train_driver --verify-only mode cleanly runs end-to-end
        from scripts.colab_train_driver import parse_args as colab_parse_args, run_colab_training

        v_stats = run_colab_training(
            colab_parse_args([
                "--config", str(REPO_ROOT / "configs" / "crux_tiny_debug.yaml"),
                "--data-dir", str(FINAL_DATA),
                "--output-dir", str(Path(tmpdir) / "colab_verify"),
                "--cpu",
                "--verify-only",
            ])
        )
        assert v_stats["params_total"] > 0 and np.isfinite(v_stats["loss"])

        # Verify spot-GPU resume preserves Stage-1 optimizer state cleanly
        res_dir = Path(tmpdir) / "resume_run"
        cfg_res = load_config(REPO_ROOT / "configs" / "crux_tiny_debug.yaml")
        cfg_res.train.output_dir = str(res_dir)
        cfg_res.train.val_max_batches = 1
        cfg_res.train.eval_max_batches = 1
        cfg_res.train.stage1.save_interval = 2
        cfg_res.train.stage1.eval_interval = 2
        tr1 = CruxTrainer(cfg_res, dist_state=dist_state, output_dir=res_dir)
        tr1.fit(stage="1", max_steps=2)
        assert tr1.global_step == 2
        tr2 = CruxTrainer(cfg_res, dist_state=dist_state, output_dir=res_dir)
        tr2.fit(stage="1", resume="auto", max_steps=3)
        assert tr2.global_step == 3, f"Expected global_step=3 after resume, got {tr2.global_step}"

        # Build small precedent index from real train parquet and run full inference + offline translator
        from scripts.build_retrieval_index import build_index

        idx_dir = run_dir / "idx"
        build_index(
            config_path=run_dir / "resolved_config.yaml",
            checkpoint_path=ckpt_path,
            output_dir=idx_dir,
            max_items=60,
            batch_size=16,
            split="train",
        )
        planner = CruxPlanner.from_checkpoint(
            checkpoint_path=ckpt_path,
            config_path=run_dir / "resolved_config.yaml",
            index_dir=idx_dir,
            device=torch.device("cpu"),
        )
        rx = planner.diagnose_and_plan(
            baseline_text="모바일 일정관리 앱 시장은 노션, 구글 캘린더, 투두리스트 복제품으로 포화 상태이며 사용자 유지율이 10% 미만이다.",
            proposal_text="혁신적인 AI 초개인화 차세대 올인원 슈퍼앱으로 채팅·캘린더·쇼핑·커뮤니티를 한 화면에 다 담았다.",
        )
        assert rx.verdict_tier in ("GRAVEYARD_RISK", "BORDERLINE_ME_TOO", "HIGH_LEVERAGE_CRUX")
        assert -100.0 <= rx.forecast.disruption_cd100 <= 100.0
        assert len(rx.board_bottlenecks) >= 1
        assert len(rx.surgical_pivots) == cfg.inference.num_pivots

        rendered = render_deterministic_report(rx, lang="ko")
        fid = verify_translation_fidelity(rx, rendered)
        assert fid["passed"], f"Fidelity verification failed: {fid}"

        print(
            f"[PASS 4] Real Parquet 3-stage training + ckpt reload + 7-pillar eval + Korean E2E planning PASSED! "
            f"(eval twin_acc={test_report['twins']['energy_rank_acc']:.2%}, "
            f"grave_AUC={test_report['graveyard']['roc_auc']:.3f}, "
            f"pivots={len(rx.surgical_pivots)})",
            flush=True,
        )


def main():
    test_01_static_zero_llm_and_zero_leak()
    test_02_all_presets_meta_params_and_dynamic_operators()
    test_03_full_ddp_grad_flow_and_losses()
    test_04_real_parquet_end_to_end_pipeline()
    print("\nALL CRUX ARCHITECTURE & END-TO-END VERIFICATION TESTS PASSED (100%).", flush=True)


if __name__ == "__main__":
    main()
