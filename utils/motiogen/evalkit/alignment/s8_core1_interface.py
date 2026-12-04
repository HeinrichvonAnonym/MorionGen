"""Versioned, lossless measured-force interface and interval reason ledger."""
import numpy as np
from .s8_core1_access import OUT, FLAGS, require_actor, write, asset


def interval_ledger(row, z):
    """Evidence flags overlap; boundaries never silently drop original rows."""
    n = len(z['time'])
    reasons = {
        'sensor_nonfinite': ~z['finite_native'].reshape(n, 8, 5).all((1, 2)),
        'optical_force_hard_conflict': z['hard_conflict'],
        'optical_foot_missing': ~z['optical_available'].all(1),
        'two_feet_same_board': z['shared_board'],
        'unmeasured_nonfoot_support_possible': z['nonfoot_possible'],
        'unassigned_active_board': z['unassigned_active'],
        'offboard_or_cross_board_foot': ((z['contact_code'] == 0) & z['optical_available']
                                       & ~z['full_containment'].any(2)).any(1),
        'native_transition_or_subthreshold': (z['contact_code'] > 0).all(1) & ~z['complete_cell'],
        'incomplete_two_foot_observation': ~z['complete_cell'],
        'no_valid_frozen_kinematics': ~z['q_valid'],
    }
    keys = list(reasons)
    bits = sum(reasons[k].astype(np.uint16) << i for i, k in enumerate(keys))
    signature = np.column_stack((bits, z['assignment'], z['contact_code']))
    edges = np.r_[0, np.flatnonzero(np.any(signature[1:] != signature[:-1], axis=1)) + 1, n]
    intervals = []; ids = np.empty(n, np.int32)
    for identifier, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        ids[lo:hi] = identifier
        names = [k for k in keys if reasons[k][lo]]
        buckets = [3, 4]  # Fixed engineering adaptation and unresolved BSIP metadata.
        if any(k in names for k in keys[:2]): buckets.append(1)
        if any(k in names for k in keys[2:]): buckets.append(2)
        intervals.append(dict(interval_id=identifier, optical_start=int(lo), optical_end_exclusive=int(hi),
            native_start=int(lo*8), native_end_exclusive=int(hi*8),
            native_start_time_s=float(z['native_time'][lo*8]),
            native_end_time_exclusive_s=float(z['native_time'][(hi-1)*8+7]+1/2000),
            unscored_reasons=names, issue_buckets=sorted(buckets),
            foot_state=z['contact_code'][lo].tolist(), plate_index=z['assignment'][lo].tolist(),
            source_eligible=bool(z['eligible'][lo])))
    if sum(i['optical_end_exclusive']-i['optical_start'] for i in intervals) != n:
        raise AssertionError('interval_denominator_lost')
    return dict(intervals=intervals, interval_ids=ids, reason_bits=bits,
                reason_definitions=keys, reason_frames={k:int(v.sum()) for k,v in reasons.items()},
                bucket_flags=sorted(set(k for i in intervals for k in i['issue_buckets'])))


def publish_interface(row, z):
    sid = require_actor(row['actor_id'])
    dest = OUT/('han__'+sid)/'external_interface'; dest.mkdir(exist_ok=True)
    ledger = interval_ledger(row, z)
    arrays = dest/(row['motion_id']+'.npz')
    np.savez_compressed(arrays, optical_interval_id=ledger.pop('interval_ids'),
                        optical_reason_bits=ledger.pop('reason_bits'))
    receipt = dict(schema='s8-core1-external-force-v1', actor_id=row['actor_id'],
        motion_id=row['motion_id'], source=row['source'], native_arrays=row['arrays'],
        interval_arrays=asset(arrays), optical_frames=len(z['time']), native_frames=len(z['native_time']),
        fields=dict(native_time='native_time', plate_force='force_N', plate_moment='moment_origin_Nm',
            plate_reference_point='fixed world origin [0,0,0] m', optical_validity='isfinite(points)',
            native_foot_tristate='native_contact_code', foot_wrench='native_foot_wrench',
            optical_plate_assignment='assignment', assignment_basis='raw optical containment + positive normal >20 N',
            native_interval_id='repeat optical_interval_id eight times; native tristate stays sample-specific',
            raw_analog='raw_analog', scaled_voltage='analog_V', calibration='calibration_matrix',
            rotation='plate_rotation', electrical_origin='electrical_origin_local_m'),
        state_codes={'0':'unknown: NaN wrench','1':'independently optical airborne: physical zero','2':'measured assigned'},
        basis='OpenSim Y-up; laboratory report is [X,-Z,Y]',
        calibration_chain='(raw-OFFSET)*SCALE*GEN_SCALE -> CAL_MATRIX -> N/Nmm to N/Nm -> plate rotation -> world-origin moment',
        parameter_source='Exact original C3D hash above; no estimated calibration, offset, clock or extrinsics',
        shared_board_policy='Only sum all raw plate wrenches for diagnostics; no guessed foot split',
        **ledger, **FLAGS)
    return write(dest/(row['motion_id']+'.json'), receipt)
