"""
End-to-End Local Sanity & Overfit Verification Suite for `급소 (CRUX)` A100 Upgrade.

Verifies all 5 root-cause fixes before spending a single won on A100 GPU hours:
1. Zero Hype Struct-Mismatch Drift: identical text in clean vs hype yields 0.000000 drift.
2. Full 4-Organ Gradient Flow: encoder (byte_emb, role_emb, byte_blocks), core, world, flow_gen > 0.
3. Multi-Step Equilibrium Ponder Health: ponder_cost does NOT collapse to 1.0.
4. True FP32 Scalar Readout under BF16 Autocast: outputs stay float32 with 0 exact ties.
5. Raw-Text Hard-Twin Overfit Proof: 32 twin pairs overfit from ~50% -> >=95% with wide energy gap!
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crux_model.config import load_config
from crux_model.data.byte_codec import encode_structural_channels, encode_utf8_bytes
from crux_model.losses.crux_losses import CruxLossEngine
from crux_model.models.crux_brain import CruxBrain


def _make_synthetic_twin_batch(n_pairs: int = 32, max_b: int = 192, max_p: int = 256):
    """
    Build 32 realistic surface-similar twin pairs where winners subtract friction / hit the crux
    and losers bloat features with flashy hype fluff. Pure UTF-8 bytes, zero struct shortcuts.
    """
    domains = [
        ("mobile habit tracker with 80% day-3 dropoff due to manual logging",
         "remove manual buttons completely and auto-detect habits from calendar and payment hooks",
         "add AI MBTI coach, 12 motivational personas, NFT streak badges, and social feed"),
        ("indie racing game market flooded with generic realistic simulators",
         "build custom modular car parts assembly with extreme arcade speed and 3v3 team drafting",
         "time-loop narrative where players rewind to become NPC clones with 14 dialogue branches"),
        ("audio generation research stuck on incremental transformer attention tweaks",
         "strip beats into raw acapella mumble and compress mumble into discrete DNA codes",
         "multi-modal hierarchical semantic contrastive emotional alignment unified framework"),
        ("B2B construction site logistics struggling with messy phone dispatch",
         "single-click portable toilet route dispatch and automated cleaning photo proof",
         "next-gen AI-powered metaverse blockchain ERP dashboard with predictive synergy"),
        ("indie roguelike deckbuilder players quitting after slow 20-minute tutorials",
         "zero tutorial, 3-card instant combat loop with 0.05s hitstop and immediate synergy",
         "epic 40-hour lore codex, crafting workbench, fishing minigame, and guild auction house"),
        ("developer CLI tool ecosystem bloated with 500-line YAML configs",
         "zero-config single binary that infers project graph in 12ms and runs incremental cache",
         "enterprise cloud portal with AI copilot wizard, custom DSL, and 18 role permissions"),
        ("language learning apps failing because learners hate flashcards",
         "live 60-second voice shadowing on real movie clips with instant syllable pitch overlay",
         "gamified virtual campus with customizable avatars, lootboxes, and AI grammar essays"),
        ("short-form cooking recipes buried under 2000-word SEO life stories",
         "one-screen 3-ingredient pan-timing bar with live heat audio cues and zero scrolling",
         "AI nutritionist meal planner with grocery blockchain tracking and community blog"),
    ]

    b_ids_l, b_msk_l = [], []
    w_ids_l, w_msk_l = [], []
    l_ids_l, l_msk_l = [], []
    w_tgt_l, l_tgt_l = [], []
    w_diff_l, l_diff_l = [], []
    surf_l, gap_l, pw_l = [], [], []

    for i in range(n_pairs):
        base, win_core, lose_core = domains[i % len(domains)]
        variant_tag = f" [case-{i:02d} tier-{(i % 4) + 1}]"
        b_txt = base + variant_tag
        w_txt = f"For {base.split()[0]}: {win_core}.{variant_tag}"
        l_txt = f"For {base.split()[0]}: {lose_core}.{variant_tag}"

        bi, bm = encode_utf8_bytes(b_txt, max_b)
        wi, wm = encode_utf8_bytes(w_txt, max_p)
        li, lm = encode_utf8_bytes(l_txt, max_p)
        b_ids_l.append(bi)
        b_msk_l.append(bm)
        w_ids_l.append(wi)
        w_msk_l.append(wm)
        l_ids_l.append(li)
        l_msk_l.append(lm)

        w_tgt_l.append(np.array([0.84, 0.62, 0.88, 0.85], dtype=np.float32))
        l_tgt_l.append(np.array([0.18, -0.35, 0.20, 0.16], dtype=np.float32))
        w_diff_l.append(np.zeros((512,), dtype=np.float32))
        l_diff_l.append(np.zeros((512,), dtype=np.float32))
        surf_l.append(0.52)
        gap_l.append(0.69)
        pw_l.append(1.0)

    twin_batch = {
        "baseline_bytes": torch.from_numpy(np.stack(b_ids_l)),
        "baseline_mask": torch.from_numpy(np.stack(b_msk_l)),
        "winner_bytes": torch.from_numpy(np.stack(w_ids_l)),
        "winner_mask": torch.from_numpy(np.stack(w_msk_l)),
        "loser_bytes": torch.from_numpy(np.stack(l_ids_l)),
        "loser_mask": torch.from_numpy(np.stack(l_msk_l)),
        "winner_diff_vec": torch.from_numpy(np.stack(w_diff_l)),
        "loser_diff_vec": torch.from_numpy(np.stack(l_diff_l)),
        "winner_targets": torch.from_numpy(np.stack(w_tgt_l)),
        "loser_targets": torch.from_numpy(np.stack(l_tgt_l)),
        "surface_similarity": torch.tensor(surf_l, dtype=torch.float32),
        "score_gap": torch.tensor(gap_l, dtype=torch.float32),
        "pair_weight": torch.tensor(pw_l, dtype=torch.float32),
    }

    # Also construct a matching item batch (half winners, half losers)
    half = n_pairs // 2
    p_ids = torch.cat([twin_batch["winner_bytes"][:half], twin_batch["loser_bytes"][half:]], dim=0)
    p_msk = torch.cat([twin_batch["winner_mask"][:half], twin_batch["loser_mask"][half:]], dim=0)
    tgts = torch.cat([twin_batch["winner_targets"][:half], twin_batch["loser_targets"][half:]], dim=0)
    buckets = torch.cat([torch.full((half,), 2, dtype=torch.long), torch.zeros((n_pairs - half,), dtype=torch.long)])
    sc = torch.randn((n_pairs, 3, 512), dtype=torch.float32) * 0.1
    sv = torch.rand((n_pairs, 3), dtype=torch.float32)

    item_batch = {
        "baseline_bytes": twin_batch["baseline_bytes"].clone(),
        "baseline_mask": twin_batch["baseline_mask"].clone(),
        "proposal_bytes": p_ids,
        "proposal_mask": p_msk,
        "hype_proposal_bytes": p_ids.clone(),  # identical text for Check 1!
        "hype_proposal_mask": p_msk.clone(),
        "struct_channels": sc,
        "scalars": sv,
        "targets": tgts,
        "outcome_bucket": buckets,
        "sample_weight": torch.ones((n_pairs,), dtype=torch.float32),
    }
    return item_batch, twin_batch


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)

    cfg = load_config(ROOT / "configs" / "crux_tiny_debug.yaml")
    cfg.model.backprop_last_k = cfg.model.eq_steps_train  # full backprop across all equilibrium steps
    cfg.model.dropout = 0.0
    cfg.model.p_struct_drop = 0.65

    model = CruxBrain(cfg.model)
    loss_engine = CruxLossEngine(cfg.loss)
    item_b, twin_b = _make_synthetic_twin_batch(n_pairs=32)

    # ------------------------------------------------------------------
    # CHECK 1: Zero Hype Struct-Mismatch Drift (identical text -> 0.0)
    # ------------------------------------------------------------------
    model.eval()
    with torch.no_grad():
        eval_out = model.forward_item(item_b, compute_flow=False, compute_hype=True)
    hype_drift = (eval_out["hype_energy"] - eval_out["hype_ref_energy"]).abs().max().item()
    assert hype_drift < 1e-6, f"FAIL Check 1: Hype struct-mismatch drift = {hype_drift:.6f}"
    print(f"[PASS 1] Zero Hype Struct-Mismatch Drift: max |E_hype - E_ref| = {hype_drift:.8f}")

    # ------------------------------------------------------------------
    # CHECK 2 & 3: Full 4-Organ Gradient Flow + Multi-Step Ponder Health
    # ------------------------------------------------------------------
    model.train()
    out_joint = model(item_b, mode="joint", compute_flow=True, compute_hype=True, twin_batch=twin_b)
    l_item = loss_engine.compute_item_loss(out_joint["item"], item_b)
    l_twin = loss_engine.compute_twin_loss(out_joint["twin"], twin_b)
    total_loss = l_item["total"] + l_twin["total"]
    total_loss.backward()

    def _gn(m):
        return float(sum(p.grad.detach().float().pow(2).sum().item() for p in m.parameters() if p.grad is not None) ** 0.5)

    enc_gn = _gn(model.encoder)
    role_gn = float(model.encoder.role_emb.weight.grad.detach().float().norm().item())
    core_gn = _gn(model.core)
    world_gn = _gn(model.world)
    flow_gn = _gn(model.flow_gen)
    ponder_init = float(l_item["ponder"].item())

    assert enc_gn > 1e-3 and role_gn > 1e-4, f"FAIL Check 2: Encoder gradient dead! enc={enc_gn}, role={role_gn}"
    assert core_gn > 1e-3 and world_gn > 1e-3 and flow_gn > 1e-3, "FAIL Check 2: Organ gradient dead!"
    assert ponder_init > 1.5, f"FAIL Check 3: Ponder collapsed to 1-step ({ponder_init:.3f})"
    print(
        f"[PASS 2] 4-Organ Gradient Flow Alive: "
        f"E={enc_gn:.3f} (role={role_gn:.4f}) | C={core_gn:.3f} | W={world_gn:.3f} | F={flow_gn:.3f}"
    )
    print(f"[PASS 3] Multi-Step Equilibrium Ponder Alive: ponder_steps = {ponder_init:.2f}")

    # ------------------------------------------------------------------
    # CHECK 4: True FP32 Scalar Readout under BF16 Autocast (0 ties)
    # ------------------------------------------------------------------
    model.eval()
    with torch.no_grad(), torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        bf16_twin = model.forward_twin(twin_b)
    e_w = bf16_twin["win"]["energy"]
    e_l = bf16_twin["lose"]["energy"]
    ties = int((e_w == e_l).sum().item())
    assert e_w.dtype == torch.float32 and e_l.dtype == torch.float32, f"FAIL Check 4: energy dtype={e_w.dtype}"
    assert ties == 0, f"FAIL Check 4: BF16 exact ties={ties}"
    print(f"[PASS 4] True FP32 Readout under BF16 Autocast: dtype={e_w.dtype}, exact_ties={ties}")

    # ------------------------------------------------------------------
    # CHECK 5: 32-Pair Raw-Text Hard-Twin Overfit Proof (~50% -> >=95%)
    # ------------------------------------------------------------------
    model.train()
    opt = torch.optim.AdamW(model.parameter_groups(weight_decay=0.01), lr=1.5e-3, betas=(0.9, 0.95))
    t0 = time.time()
    init_acc = None
    final_acc = 0.0
    final_gap = 0.0
    final_ponder = 0.0
    final_ties = 0

    for step in range(1, 61):
        opt.zero_grad(set_to_none=True)
        j_out = model(item_b, mode="joint", compute_flow=True, compute_hype=False, twin_batch=twin_b)
        li = loss_engine.compute_item_loss(j_out["item"], item_b)
        lt = loss_engine.compute_twin_loss(j_out["twin"], twin_b, twin_mult=1.5)
        loss = li["total"] + lt["total"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        acc = float(lt["twin_acc"].item())
        c_acc = float(lt["twin_comp_acc"].item())
        egap = float(lt["energy_gap_med"].item())
        ties = int(lt["exact_ties"].item())
        pnd = float(li["ponder"].item())
        if init_acc is None:
            init_acc = acc
        final_acc, final_gap, final_ponder, final_ties = acc, egap, pnd, ties
        if step in (1, 10, 20, 30, 45, 60):
            print(
                f"  [Overfit step {step:2d}/60] loss={loss.item():.3f} | "
                f"twin_acc={acc:.1%} | comp_acc={c_acc:.1%} | e_gap={egap:.4f} | "
                f"ties={ties} | ponder={pnd:.2f} | dt={time.time()-t0:.1f}s"
            )

    assert final_acc >= 0.95, f"FAIL Check 5: Overfit twin_acc={final_acc:.2%} < 95%"
    assert final_gap >= 0.20, f"FAIL Check 5: Energy gap too flat ({final_gap:.4f})"
    assert final_ties == 0, f"FAIL Check 5: Ties={final_ties}"
    assert final_ponder >= 1.5, f"FAIL Check 5: Ponder collapsed ({final_ponder:.2f})"
    print(
        f"[PASS 5] Raw-Text 32-Pair Overfit Confirmed: "
        f"{init_acc:.1%} -> {final_acc:.1%}, e_gap={final_gap:.4f}, ties={final_ties}, ponder={final_ponder:.2f}"
    )
    print("\nALL 5 CRUX A100 UPGRADE & OVERFIT CHECKS PASSED 100%!")


if __name__ == "__main__":
    main()
