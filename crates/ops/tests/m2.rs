//! M2 T2.5 tests: the acceptance criteria engine.

use glam::Vec3;
use sculpt_ops::{CmpOp, Criterion, Document, criteria_check, criteria_set, diff_revs};
use sculpt_sdf::{Primitive, SdfError, Selector};
use serde_json::json;

fn crit(
    name: &str,
    metric: &str,
    args: Option<serde_json::Value>,
    op: CmpOp,
    value: f64,
) -> Criterion {
    Criterion {
        name: name.into(),
        metric: metric.into(),
        args,
        op,
        value,
    }
}

fn by_name<'a>(res: &'a [sculpt_ops::CheckResult], name: &str) -> &'a sculpt_ops::CheckResult {
    res.iter()
        .find(|r| r.name == name)
        .unwrap_or_else(|| panic!("no result named {name}"))
}

#[test]
fn criteria_engine_pass_fail_and_lock() {
    let mut doc = Document::new(0.25, 4.0);
    let mut g = doc.grid().clone();
    g.add_primitive(&Primitive::sphere(Vec3::ZERO, 10.0));
    doc.commit("add_primitive", "сфера r=10", g);

    let n = criteria_set(
        &mut doc,
        vec![
            crit("vol_ok", "volume.mm3", None, CmpOp::Ge, 4000.0),
            crit("vol_big", "volume.mm3", None, CmpOp::Ge, 4500.0),
            crit("one_piece", "components.count", None, CmpOp::Eq, 1.0),
            crit("area_le", "surface_area.mm2", None, CmpOp::Le, 1300.0),
            crit(
                "sym_x",
                "symmetry.iou",
                Some(json!({"axis": 0})),
                CmpOp::Ge,
                0.99,
            ),
            crit(
                "sym_mean",
                "symmetry.mean_mm",
                Some(json!({"axis": 1, "target": 0.0})),
                CmpOp::Within,
                0.05,
            ),
            crit(
                "thick",
                "thickness.median_mm",
                Some(json!({"samples": 150})),
                CmpOp::Ge,
                19.0,
            ),
            crit("ref_iou", "mystery.metric", None, CmpOp::Ge, 0.9),
            crit("sil_no_ref", "silhouette.iou", None, CmpOp::Ge, 0.9),
        ],
    );
    assert_eq!(n, 9);
    assert_eq!(doc.criteria.len(), 9);

    let res = criteria_check(&doc);
    assert_eq!(res.len(), 9);
    let r = by_name(&res, "vol_ok");
    assert!(r.pass && r.error.is_none());
    assert!((r.value - 4188.8).abs() < 30.0, "volume {}", r.value);
    assert!((r.margin - (r.value - 4000.0)).abs() < 1e-6);
    assert_eq!(r.target, 4000.0);
    let r = by_name(&res, "vol_big");
    assert!(!r.pass);
    assert!(r.margin < 0.0);
    let r = by_name(&res, "one_piece");
    assert!(r.pass);
    assert_eq!(r.value, 1.0);
    assert_eq!(r.margin, 0.0);
    let r = by_name(&res, "area_le");
    assert!(r.pass, "area {} should be <= 1300", r.value);
    assert!((r.value - 1256.6).abs() < 20.0);
    let r = by_name(&res, "sym_x");
    assert!(r.pass, "sym iou {}", r.value);
    let r = by_name(&res, "sym_mean");
    assert!(r.pass, "sym mean {}", r.value);
    assert_eq!(r.target, 0.0);
    assert!((r.margin - (0.05 - r.value.abs())).abs() < 1e-6);
    let r = by_name(&res, "thick");
    assert!(r.pass, "thickness {}", r.value);
    assert!(r.value > 19.0 && r.value < 21.0);
    // An unknown metric fails with an error, never passes.
    let r = by_name(&res, "ref_iou");
    assert!(!r.pass);
    assert!(r.error.as_deref().unwrap().contains("mystery.metric"));
    // silhouette.iou needs a reference: without refs it is an error too.
    let r = by_name(&res, "sil_no_ref");
    assert!(!r.pass);
    assert!(r.error.as_deref().unwrap().contains("args.ref"));

    // `within` without args.target is an error.
    criteria_set(
        &mut doc,
        vec![crit(
            "bad_within",
            "symmetry.mean_mm",
            Some(json!({"axis": 0})),
            CmpOp::Within,
            0.1,
        )],
    );
    let r = &criteria_check(&doc)[0];
    assert!(!r.pass);
    assert!(r.error.as_deref().unwrap().contains("target"));

    // Lock: tag and lock the +X cap as "eyes", commit.
    let mut g = doc.grid().clone();
    let sel = Selector::Sphere {
        center: Vec3::new(10.0, 0.0, 0.0),
        radius: 2.5,
    };
    assert!(g.assign_region(&sel, "eyes", None).unwrap() > 0);
    g.lock_region("eyes", true).unwrap();
    let r_lock = doc.commit("assign_region", "регион eyes + замок", g);

    criteria_set(
        &mut doc,
        vec![
            crit(
                "eyes_locked",
                "lock.violation_mm",
                Some(json!({"region": "eyes"})),
                CmpOp::Le,
                0.0,
            ),
            crit("rev_iou", "revision.iou", None, CmpOp::Ge, 0.9),
            crit("rev_p95", "revision.surface_p95_mm", None, CmpOp::Le, 1.0),
        ],
    );
    let res = criteria_check(&doc);
    let r = by_name(&res, "eyes_locked");
    assert!(r.pass, "no violation expected: {r:?}");
    assert_eq!(r.value, 0.0);
    assert!(r.margin >= 0.0);
    // The last commit was lock-only: IoU vs parent is 1.0, surface distance 0.
    let r = by_name(&res, "rev_iou");
    assert!(
        r.pass && (r.value - 1.0).abs() < 1e-6,
        "rev iou {}",
        r.value
    );
    let r = by_name(&res, "rev_p95");
    assert!(r.pass && r.value <= 1.0);

    // A hard edit on the locked region is rejected and leaves the doc untouched.
    let mut g = doc.grid().clone();
    let before = doc.current_id();
    let err = g
        .inflate(
            &Selector::Sphere {
                center: Vec3::new(10.0, 0.0, 0.0),
                radius: 1.0,
            },
            0.5,
            0.0,
        )
        .unwrap_err();
    assert!(
        matches!(err, SdfError::Locked { .. }),
        "expected LOCKED, got {err:?}"
    );
    assert_eq!(doc.current_id(), before);

    // Simulate a violation: unlock, inflate the eyes cap, re-lock, commit.
    let mut g = doc.grid().clone();
    g.lock_region("eyes", false).unwrap();
    let sel = Selector::Sphere {
        center: Vec3::new(10.0, 0.0, 0.0),
        radius: 2.0,
    };
    g.inflate(&sel, 0.4, 1.0).unwrap();
    g.lock_region("eyes", true).unwrap();
    doc.commit("inflate", "правка запертого региона (нарушение)", g);
    assert!(doc.current_id() > r_lock);

    let res = criteria_check(&doc);
    let r = by_name(&res, "eyes_locked");
    assert!(!r.pass, "violation must fail: {r:?}");
    assert!(r.value > 0.3, "violation magnitude {}", r.value);
    assert!(r.margin < 0.0);
    let r = by_name(&res, "rev_iou");
    assert!(
        r.value < 1.0 && r.value > 0.8,
        "rev iou after inflate {}",
        r.value
    );
    let r = by_name(&res, "rev_p95");
    assert!(r.value > 0.0 && r.value < 1.0, "rev p95 {}", r.value);
    // The diff agrees with the metric.
    let d = diff_revs(&doc, doc.current().parent.unwrap(), doc.current_id()).unwrap();
    assert!((d.iou as f64 - by_name(&res, "rev_iou").value).abs() < 1e-6);
    assert!((d.p95_surface_mm as f64 - by_name(&res, "rev_p95").value).abs() < 1e-6);

    // Explicit revision pair: rev 0 (empty) vs rev 1 (sphere).
    criteria_set(
        &mut doc,
        vec![crit(
            "empty_vs_sphere",
            "revision.iou",
            Some(json!({"a": 0, "b": 1})),
            CmpOp::Le,
            0.1,
        )],
    );
    let r = &criteria_check(&doc)[0];
    assert!(r.pass, "empty vs sphere iou {}", r.value);
    assert_eq!(r.value, 0.0);

    // Unknown revision in args is an error, not a pass.
    criteria_set(
        &mut doc,
        vec![crit(
            "bad_rev",
            "revision.iou",
            Some(json!({"a": 0, "b": 99})),
            CmpOp::Ge,
            0.0,
        )],
    );
    let r = &criteria_check(&doc)[0];
    assert!(!r.pass);
    assert!(r.error.as_deref().unwrap().contains("unknown revision"));
    assert_eq!(doc.revisions().len(), 4);
}
