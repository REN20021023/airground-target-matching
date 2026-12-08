"""Run a two-scene R-E file smoke test on built-in artificial inputs only."""
from argparse import ArgumentParser
from dataclasses import asdict, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .annotation_export_stream import GRIFFIN_EXPORT_LAYOUT
from .plan_rollup import PlannedScene, rollup_plan
from .smoke_r_e import SIDES, _SceneFixture, _SINGLE_SCENE, _TOY_PARAMETERS, _run_fixture_files


CASES = ('complete', 'missing-scene', 'search-limited')
# This is a different artificial case, not a copy of the active scene. Keep
# the repeated local frame key, but give it its own subplan and reference.
_EMPTY_TRUTH = (('missed-car', 'car', (10, 12, 0)), ('missed-ped', 'pedestrian', (20, 24, 0)))
_EMPTY_SCENE = _SceneFixture(
    'synthetic-re-empty-smoke-v1', 'synthetic-empty-scene', 'toy-empty-prediction-scene',
    (_SINGLE_SCENE.frame_refs[-1],), (410_000,), (), {side: (_EMPTY_TRUTH,) for side in SIDES},
    (2,), reference_prefix='toy-empty',
)


def run_smoke(*, case='complete'):
    if case not in CASES:
        raise ValueError('expected a built-in synthetic coverage case')
    fixtures = (_SINGLE_SCENE, _EMPTY_SCENE)
    roster = tuple(PlannedScene(fixture.scene_ref, fixture.plan_ref, fixture.frame_refs) for fixture in fixtures)
    # The file protocol publishes both arms together. Force genuine nonpublication
    # through the candidate cap rather than fabricate a one-arm publication.
    parameters = replace(_TOY_PARAMETERS, max_candidates=1) if case == 'search-limited' else _TOY_PARAMETERS
    scores, evidence = {}, []
    with TemporaryDirectory(prefix='rjy-re-plan-smoke-') as directory:
        for fixture in fixtures:
            if case == 'missing-scene' and fixture is _EMPTY_SCENE:
                continue
            root = Path(directory) / fixture.scene_ref
            root.mkdir()
            run = _run_fixture_files(root, fixture, annotation_layout=GRIFFIN_EXPORT_LAYOUT,
                                     geometry_input='pinned-file', parameters=parameters)
            scores[fixture.scene_ref] = run.score
            frames = [dict({key: row[key] for key in ('frame_ref', 'search_status', 'relation_status',
                                                       'geometry_ref', 'baseline', 'relation')}, gt_total=frame.gt_total)
                      for row, frame in zip(run.published, run.score.frames, strict=True)]
            evidence.append(dict(scene_ref=fixture.scene_ref, plan_ref=run.score.plan_ref,
                                 snapshot_sha256=run.plan.snapshot_sha256, publication_sha256=run.publication_sha256,
                                 frames=frames))
    pooled = rollup_plan(plan_ref='synthetic-re-file-rollup-v1', planned_scenes=roster, scores=scores)
    baseline, relation = pooled.baseline_total, pooled.relation_total
    rollup = dict(asdict(pooled), planned_frames=pooled.planned_frames, planned_arm_slots=pooled.planned_arm_slots,
                  baseline_micro_f1=None if baseline is None else baseline.f1,
                  relation_micro_f1=None if relation is None else relation.f1,
                  delta_counts=pooled.delta_counts, delta_micro_f1=pooled.delta_micro_f1)
    return dict(schema='re-synthetic-plan-file-smoke-v1', scope='synthetic_only', case=case,
                rollup=rollup, file_evidence=evidence)


def main(argv=None):
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--case', choices=CASES, default='complete', help='built-in fixture variant, not a path')
    args = parser.parse_args(argv)
    print(json.dumps(run_smoke(case=args.case), allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
