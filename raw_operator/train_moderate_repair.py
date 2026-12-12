"""Resume second-rung repair only from a verified sparse checkpoint."""
import argparse
import fcntl
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from easy_consensus import atomic
from fit_history import ShadowRepair, ReverseEvidenceRepair, ContextualRepair
from fit_prediction import PredictionRepair, prediction_loss, raw_assignment_loss, history_trust_loss
from moderate_repair_cases import (
    CLUTTER_INDEPENDENT, CLUTTER_SPARSE_INDEPENDENT, CONTEXT_INDEPENDENT, CONTEXT_SPARSE_INDEPENDENT,
    PREDICTION_INDEPENDENT, PREDICTION_SPARSE_INDEPENDENT,
    ISOLATED_PREDICTION_INDEPENDENT, ISOLATED_PREDICTION_SPARSE_INDEPENDENT,
    CONTRAST_INDEPENDENT, CONTRAST_SPARSE_INDEPENDENT,
    TRUST_INDEPENDENT, TRUST_SPARSE_INDEPENDENT,
    INDEPENDENT, SPARSE_REPLAY_INDEPENDENT, SPARSE_REPLAY_VALIDATION, VALIDATION,
    moderate_case, training_case,
)
from repair_curriculum import DIR, case, meets_quality_gate, status
from repair_rescored import check, loop


def evaluation_cases(seeds, make_case):
    return [(*make_case(seed), seed % 4) for seed in seeds]


def evaluation(model, moderate, sparse):
    return dict(moderate=check(model, moderate), sparse=check(model, sparse))


def gates(value):
    return all(meets_quality_gate(x) for x in value.values())


def objective(passes, target, k, protect_clutter=False):
    loss = 0.
    real = target < k
    pair_mask = real[:, None] & real[None]
    equal = (target[:, None] == target[None])[pair_mask].float()
    for j, (logits, affinity, previous, _) in enumerate(passes):
        clean = previous == target
        point = F.cross_entropy(logits, target, reduction='none')
        pair = (F.binary_cross_entropy_with_logits(affinity[pair_mask], equal)
                if pair_mask.any() else logits.new_zeros(()))
        alternatives = logits.masked_fill(F.one_hot(previous, k + 1).bool(), -1e4)
        keep = logits.gather(1, previous[:, None]).squeeze(1)
        excess = F.relu(.4 + alternatives.amax(1) - keep)
        preserve = (excess * clean).mean()
        clutter_precision = logits.new_zeros(())
        if protect_clutter:
            # Balance the minority of true clutter within a mixed scene.
            # No extra loss on real observations tentatively called clutter:
            # they still have to recover under the ordinary repair loss.
            correct_clutter = clean & ~real
            clutter_precision = (excess * correct_clutter).sum() / correct_clutter.sum().clamp_min(1)
        loss += (.42 if not j else .58) * ((torch.where(clean, 1., 3.) * point).mean()
                                           + .35 * pair + .5 * preserve + .5 * clutter_precision)
    return loss


def run(source, out, protect_clutter=False, context_warmstart=None, prediction_warmstart=None,
        isolate_raw_head=False,contrast_raw=False,trust_history=False):
    qualification = json.loads((source.parent / 'test.json').read_text())
    initial = torch.load(source, weights_only=True)
    if initial.get('terminal') != 'sparse_validation_passed' or not meets_quality_gate(qualification):
        raise SystemExit('Second rung requires an independent sparse pass.')
    out.mkdir(exist_ok=True, parents=True)
    lock = (out / 'run.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('Trainer already active.')
    torch.set_num_threads(2)
    torch.manual_seed(6683)
    reverse = bool(initial.get('reverse_evidence', False))
    contextual = context_warmstart is not None
    predictive = prediction_warmstart is not None
    if contextual or predictive:
        assert reverse and protect_clutter
        model = PredictionRepair(isolate_raw_head=isolate_raw_head,contrast_raw=contrast_raw,trust_history=trust_history) if predictive else ContextualRepair()
        warm = torch.load(context_warmstart or prediction_warmstart,weights_only=True)
        assert warm.get('protect_clutter') and warm.get('reverse_evidence') and not warm.get('raw_context')
        missing,extra = model.load_state_dict(warm['model'],strict=False)
        prefix='pred_' if predictive else 'raw_context_'
        assert missing and all(key.startswith(prefix) for key in missing) and not extra
        warm_step = warm['step']
    else:
        model = ReverseEvidenceRepair() if reverse else ShadowRepair()
        model.load_state_dict(initial['model'])
        warm_step = None
    if isolate_raw_head:
        for name,p in model.named_parameters():
            p.requires_grad_(name.startswith('pred_'))
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=.0003)
    resume = out / 'resume.pt'
    first = stale = hits = 0
    elapsed = 0.
    best = float('inf')
    terminal = None
    eligible_test = CONTEXT_INDEPENDENT if contextual else CLUTTER_INDEPENDENT if protect_clutter else INDEPENDENT
    eligible_sparse_test = CONTEXT_SPARSE_INDEPENDENT if contextual else CLUTTER_SPARSE_INDEPENDENT if protect_clutter else SPARSE_REPLAY_INDEPENDENT
    if predictive:
        eligible_test,eligible_sparse_test=PREDICTION_INDEPENDENT,PREDICTION_SPARSE_INDEPENDENT
    if isolate_raw_head:
        eligible_test,eligible_sparse_test=ISOLATED_PREDICTION_INDEPENDENT,ISOLATED_PREDICTION_SPARSE_INDEPENDENT
    if contrast_raw:
        eligible_test,eligible_sparse_test=CONTRAST_INDEPENDENT,CONTRAST_SPARSE_INDEPENDENT
    if trust_history:
        eligible_test,eligible_sparse_test=TRUST_INDEPENDENT,TRUST_SPARSE_INDEPENDENT

    def save_test():
        test = evaluation(
            model, evaluation_cases(eligible_test, moderate_case),
            evaluation_cases(eligible_sparse_test, lambda seed: case(seed, raw=True)),
        )
        tmp = out / 'test.tmp'
        tmp.write_text(json.dumps(test, indent=2))
        tmp.replace(out / 'test.json')
        print('independent moderate and sparse-replay', test, flush=True)

    if resume.exists():
        state = torch.load(resume, weights_only=True)
        assert state['source_step'] == initial['step'] and state.get('protect_clutter', False) == protect_clutter
        assert state.get('context_warm_step') == warm_step and state.get('raw_context',False) == contextual
        assert state.get('predictive',False) == predictive
        assert state.get('isolate_raw_head',False) == isolate_raw_head
        assert state.get('contrast_raw',False) == contrast_raw
        assert state.get('trust_history',False) == trust_history
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        first, stale, hits, elapsed, best, terminal = (
            state[x] for x in ('step', 'stale', 'hits', 'active_seconds', 'best', 'terminal')
        )
    if terminal:
        status(out, phase=terminal, step=first, active_seconds=elapsed)
        if terminal == 'moderate_validation_passed' and not (out / 'test.json').exists():
            save_test()
        return
    t0 = time.monotonic()
    active = lambda: elapsed + time.monotonic() - t0
    status(out, phase='building_validation', step=first, active_seconds=active())
    moderate = evaluation_cases(VALIDATION, moderate_case)
    sparse = evaluation_cases(SPARSE_REPLAY_VALIDATION, lambda s: case(s, raw=True))
    if not first:
        print('parent on both validation banks', evaluation(model, moderate, sparse), flush=True)
    for step in range(first + 1, 100_000_000):
        model.train()
        b, raw, start, target, k = training_case(step,stream=651000 if (contextual or predictive) else 631000)
        predictions=[] if predictive else None
        passes, _ = loop(model, b, raw, start, k,predictions=predictions)
        loss = objective(passes, target, k, protect_clutter)
        if predictive:
            loss=loss+.3*torch.stack([prediction_loss(p,raw,target,k) for p in predictions]).mean()
        if contrast_raw:
            loss=loss+.5*torch.stack([raw_assignment_loss(p,target,k) for p in predictions]).mean()
        if trust_history:
            loss=loss+.35*torch.stack([history_trust_loss(p,a[2],target,k) for p,a in zip(predictions,passes)]).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
        optimizer.step()
        if step % 20 == 0:
            status(out, phase='training_moderate', step=step, active_seconds=active())
        if step % 400:
            continue
        validation = evaluation(model, moderate, sparse)
        # Require both banks independently. The objective for selecting a
        # pre-qualifying diagnostic checkpoint only is equal bank weighting.
        q = sum(v['remaining'] / max(v['injected'], 1) for v in validation.values())
        hits = hits + 1 if gates(validation) else 0
        state = dict(model=model.state_dict(), step=step, source_step=initial['step'], shadow_context=True,
                     reverse_evidence=reverse, protect_clutter=protect_clutter,
                     raw_context=contextual,context_warm_step=warm_step,predictive=predictive,
                     isolate_raw_head=isolate_raw_head,contrast_raw=contrast_raw,trust_history=trust_history)
        if q < best:
            best, stale = q, 0
            atomic(state, out / 'best.pt')
        else:
            stale += 1
        if stale in (4, 8):
            for group in optimizer.param_groups:
                group['lr'] *= .5
        if step >= 6000 and hits >= 3:
            terminal = 'moderate_validation_passed'
        elif step >= 6000 and stale >= 12:
            terminal = 'moderate_plateau_needs_fix'
        atomic(dict(state, optimizer=optimizer.state_dict(), stale=stale, hits=hits,
                    active_seconds=active(), best=best, terminal=terminal), resume)
        print(json.dumps(dict(step=step, validation=validation, consecutive_passes=hits,
                              stale=stale, active_seconds=active())), flush=True)
        status(out, phase=terminal or 'training_moderate', step=step, active_seconds=active(),
               consecutive_passes=hits, stale=stale)
        if terminal:
            if terminal == 'moderate_validation_passed':
                save_test()
            return


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=DIR / 'repair_preserve_run/resume.pt')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--protect-clutter', action='store_true')
    parser.add_argument('--context-warmstart', type=Path)
    parser.add_argument('--prediction-warmstart', type=Path)
    parser.add_argument('--isolate-raw-head', action='store_true')
    parser.add_argument('--contrast-raw', action='store_true')
    parser.add_argument('--trust-history', action='store_true')
    args = parser.parse_args()
    if (args.context_warmstart or args.prediction_warmstart) and not args.protect_clutter:
        parser.error('Architecture continuations preserve the clutter-training objective.')
    if args.context_warmstart and args.prediction_warmstart:
        parser.error('Choose one architecture experiment.')
    if args.isolate_raw_head and not args.prediction_warmstart:
        parser.error('An isolated edit head requires the predictive architecture.')
    if args.contrast_raw and not args.isolate_raw_head:
        parser.error('Raw contrast is a matched continuation of the isolated experiment.')
    if args.trust_history and (not args.isolate_raw_head or args.contrast_raw):
        parser.error('History reliability must be isolated from the contrast experiment.')
    default = 'repair_moderate_trust_run' if args.trust_history else 'repair_moderate_contrast_run' if args.contrast_raw else 'repair_moderate_isolated_run' if args.isolate_raw_head else 'repair_moderate_prediction_run' if args.prediction_warmstart else 'repair_moderate_context_run' if args.context_warmstart else 'repair_moderate_clutter_run' if args.protect_clutter else 'repair_moderate_run'
    run(args.source,args.out or DIR/default,args.protect_clutter,args.context_warmstart,args.prediction_warmstart,args.isolate_raw_head,args.contrast_raw,args.trust_history)
