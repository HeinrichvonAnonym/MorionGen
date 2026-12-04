"""Content-pinned A admission and read-only K actor loading; no calibration or fit.

The caller supplies a trusted contract AssetRef (path AND expected SHA-256).
Admission grants access to the enumerated source evidence, not a ready K model.
Target identities are pinned in that contract; a caller cannot self-register a
replacement model merely by recomputing its checksum.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np

from ._io import read, verify_asset, identity, DENIALS
from .certification import validate_a_certificate
from .partitions import validate_partitions, partition_of
from ...k.actor_prior.contract import parse_model, verify_model

FLAGS = {**DENIALS, 'dynamics_model_derived': False}
CACHE_FIELDS = ('actor_cert_sha256', 'm_a_native_sha256', 'm_k_actor_sha256',
                'head_neck_attachment_sha256', 'mapping_sha256',
                'contract_sha256', 'solver_config_sha256')
CANONICAL_BODIES = ('Pelvis', 'Thorax', 'Head', 'LUpperArm', 'RUpperArm',
                    'LForearm', 'RForearm', 'LHand', 'RHand', 'LThigh', 'RThigh',
                    'LShank', 'RShank', 'LFoot', 'RFoot')


class HandoffRejected(ValueError):
    """A stable reason code suitable for the gate, tests and dashboard."""

    def __init__(self, reason, detail=''):
        self.reason = reason
        super().__init__(reason + (': ' + detail if detail else ''))


@dataclass(frozen=True)
class AssetRef:
    path: str
    sha256: str

    @classmethod
    def checked(cls, ref):
        verify_asset(ref)
        return cls(**ref)

    def as_dict(self):
        return {'path': self.path, 'sha256': self.sha256}


@dataclass(frozen=True)
class ScopedAdmission:
    contract: AssetRef
    source_id: str
    actor_id: str
    motion_id: str
    actor_certificate: AssetRef
    m_a_native: AssetRef

    @property
    def k2_0_scoped_allowed(self):
        return True


@dataclass(frozen=True)
class FrozenActor:
    admission: ScopedAdmission
    actor_version: str
    receipt: AssetRef
    model: AssetRef
    attachment: AssetRef
    mapping: AssetRef
    solver_config: AssetRef
    cache_identity: str
    protected_assets: tuple[AssetRef, ...]

    def verify_unchanged(self):
        for ref in self.protected_assets:
            AssetRef.checked(ref.as_dict())

    def check_output(self, path):
        """Reject symlink/hardlink aliases as well as literal model paths."""
        out = Path(path)
        for ref in self.protected_assets:
            old = Path(ref.path)
            if out.resolve() == old.resolve() or (out.exists() and out.samefile(old)):
                raise HandoffRejected('immutable_output_alias', str(path))
        if out.exists():
            raise HandoffRejected('output_already_exists', str(path))


def cache_key(*, actor_id, actor_version, **hashes):
    if not actor_id or not actor_version or set(hashes) != set(CACHE_FIELDS):
        raise HandoffRejected('incomplete_cache_identity')
    if any(not isinstance(v, str) or not re.fullmatch('[0-9a-f]{64}', v) for v in hashes.values()):
        raise HandoffRejected('invalid_cache_digest')
    return identity(dict(actor_id=actor_id, actor_version=actor_version, **hashes))


def load_contract(ref):
    """Validate a trusted content pin; never infer trust from a path alone."""
    try:
        doc = read(ref)
        if (doc['schema'] != 'a-to-k-skeleton-contract-v1'
                or doc['world'] != {'up': 'Y', 'gravity_direction': [0, -1, 0],
                                    'handedness': 'right', 'basis_change': 'root_left_multiply_only'}
                or doc['canonical_bodies'] != list(CANONICAL_BODIES)
                or any(doc.get(k) is not v for k, v in FLAGS.items())
                or doc['cache_fields'] != list(CACHE_FIELDS)):
            raise HandoffRejected('contract_policy_changed')
        for key in ('base_model', 'model_contract', 'feature_policy', 'disposition', 'target_registry'):
            verify_asset(doc[key])
        if doc['target_family'] != 'RajagopalLaiUhlrich2023':
            raise HandoffRejected('wrong_target_family')
        validate_partitions(doc)
        keys = [(r['source_id'], r['actor_id']) for r in doc['allowlist']]
        if len(keys) != len(set(keys)) or not keys:
            raise HandoffRejected('invalid_allowlist')
        return doc
    except HandoffRejected:
        raise
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise HandoffRejected('contract_identity_or_schema', str(exc)) from exc


def authorize_source(contract_ref, source_id, actor_id, motion_id):
    try:
        doc = load_contract(contract_ref)
        if partition_of(doc, source_id, actor_id) == 'heldout_test':
            raise HandoffRejected('heldout_test_sealed')
        deny = next((r for r in doc['denied_actors'] if
                     (r['source_id'], r['actor_id']) == (source_id, actor_id)), None)
        if deny:
            raise HandoffRejected(deny['reason'], actor_id)
        matches = [r for r in doc['allowlist'] if
                   (r['source_id'], r['actor_id']) == (source_id, actor_id)]
        if len(matches) != 1:
            raise HandoffRejected('uncertified_source_or_actor')
        row = matches[0]
        if motion_id in row['quarantined_motions']:
            raise HandoffRejected('quarantined_motion', motion_id)
        if not isinstance(motion_id, str) or motion_id not in row['motions']:
            raise HandoffRejected('unregistered_motion')
        cert = validate_a_certificate(row['certificate'])
        binding = cert['binding']
        gate = read(row['gate'])
        if (binding['actor_id'] != actor_id or gate['object'] != binding
                or gate['passed'] is not True or gate.get('certificate') != row['certificate']):
            raise HandoffRejected('certificate_identity_or_gate')
        if source_id == 'andy_optical':
            disposition = read(doc['disposition'])
            d = next(r for r in disposition['actors'] if r['actor_id'] == actor_id)
            if (d['excluded_actor'] or cert.get('retained_motions') != row['motions']
                    or row['motions'] != d['retained_motions']
                    or row['quarantined_motions'] != d['quarantined_motions']
                    or cert['disclosures']['source_findings'] != d['mandatory_disclosures']):
                raise HandoffRejected('retained_scope_or_disclosure_changed')
        elif source_id == 'collaborate_bvh':
            source = read(binding['source_validation'])
            if row['motions'] != [r['member'] for r in source['recordings']]:
                raise HandoffRejected('retained_scope_changed')
        else:
            raise HandoffRejected('uncertified_source_or_actor')
        return ScopedAdmission(AssetRef.checked(contract_ref), source_id, actor_id, motion_id,
                               AssetRef.checked(row['certificate']), AssetRef.checked(binding['model']))
    except HandoffRejected:
        raise
    except (OSError, ValueError, KeyError, TypeError, StopIteration) as exc:
        raise HandoffRejected('source_evidence_invalid', str(exc)) from exc


def target_fingerprint(path):
    """Pin fixed geometry and coordinate functions, excluding inertial claims."""
    model = ET.parse(path).getroot().find('Model')
    joints = model.find('JointSet/objects')
    return identity({'joint_xml': [ET.tostring(j, encoding='unicode') for j in joints],
                     'domain': parse_model(path),
                     'bodies': [b.get('name') for b in model.find('BodySet/objects')]})


def _audit_target(ref, doc, receipt):
    verify_asset(ref)
    domain = read(doc['model_contract'])
    issues = verify_model(ref['path'], domain)
    model = ET.parse(ref['path']).getroot().find('Model')
    base = ET.parse(doc['base_model']['path']).getroot().find('Model')
    bodies = [b.get('name') for b in model.find('BodySet/objects')]
    original = [b.get('name') for b in base.find('BodySet/objects')]
    gravity = np.fromstring(model.findtext('gravity') or '', sep=' ')
    if (issues or bodies != original or len(bodies) != 22
            or len(list(model.iter('Coordinate'))) != 39
            or gravity.shape != (3,) or not np.isfinite(gravity).all()
            or gravity[0] != 0 or gravity[1] >= 0 or gravity[2] != 0
            or target_fingerprint(ref['path']) != receipt['fixed_configuration_sha256']):
        raise HandoffRejected('target_configuration_changed', str(issues[:3]))


def _rigid_frame(value):
    t = np.asarray(value, float)
    return (t.shape == (4, 4) and np.isfinite(t).all()
            and np.allclose(t[3], [0, 0, 0, 1], rtol=0, atol=1e-12)
            and np.allclose(t[:3, :3].T@t[:3, :3], np.eye(3), rtol=0, atol=1e-10)
            and abs(np.linalg.det(t[:3, :3])-1) <= 1e-10)


def _audit_attachment_mapping(attachment, mapping, receipt, version):
    if (attachment.get('schema') != 'head-neck-attachment-v1'
            or attachment['actor_id'] != receipt['actor_id'] or attachment['version'] != version
            or attachment['m_k_actor'] != receipt['m_k_actor'] or attachment['fixed'] is not True
            or attachment['estimated_per_motion'] is not False
            or attachment.get('pose_operator') != 'independent_SO3_head_relative_to_torso'
            or set(attachment['parameters']) != {'thorax_to_neck', 'neck_to_head'}
            or not all(_rigid_frame(v) for v in attachment['parameters'].values())
            or not attachment['provenance']
            or mapping.get('schema') != 'canonical-target-mapping-v1'
            or mapping['actor_id'] != receipt['actor_id'] or mapping['m_k_actor'] != receipt['m_k_actor']
            or mapping['canonical_bodies'] != list(CANONICAL_BODIES)
            or set(mapping['dof_observability']) != set(CANONICAL_BODIES)
            or set(mapping['segments']) != set(CANONICAL_BODIES)
            or set(mapping['reference_points']) != {'pelvis', 'left_sole', 'right_sole'}):
        raise HandoffRejected('attachment_or_mapping_invalid')
    for dofs in mapping['dof_observability'].values():
        if set(dofs) != {'tx', 'ty', 'tz', 'rx', 'ry', 'rz'} or not all(
                s in ('observable', 'unobservable', 'derived_convention') for s in dofs.values()):
            raise HandoffRejected('invalid_DOF_mask')
    model = ET.parse(receipt['m_k_actor']['path']).getroot().find('Model')
    bodies = {b.get('name') for b in model.find('BodySet/objects')} | {'attachment:head', 'attachment:neck'}
    for segment in mapping['segments'].values():
        if segment['body'] not in bodies or not _rigid_frame(segment['local_frame']):
            raise HandoffRejected('invalid_canonical_segment')
    for point in mapping['reference_points'].values():
        if point.get('status') == 'unobservable':
            if 'local_m' in point:
                raise HandoffRejected('unobservable_point_filled')
            continue
        p = np.asarray(point['local_m'], float)
        if point['body'] not in bodies or p.shape != (3,) or not np.isfinite(p).all() or not point['provenance']:
            raise HandoffRejected('invalid_reference_point')


def load_actor(admission, *, actor_version, solver_config):
    """Load only an independently registered target; an empty registry rejects."""
    try:
        fresh = authorize_source(admission.contract.as_dict(), admission.source_id,
                                 admission.actor_id, admission.motion_id)
        if fresh != admission:
            raise HandoffRejected('admission_identity_changed')
        doc = load_contract(admission.contract.as_dict())
        registry = read(doc['target_registry'])
        keys = [(r['source_id'], r['actor_id'], r['version']) for r in registry['actors']]
        if len(keys) != len(set(keys)):
            raise HandoffRejected('multiple_actor_models')
        entries = [r for r in registry['actors'] if
                   (r['source_id'], r['actor_id'], r['version']) ==
                   (admission.source_id, admission.actor_id, actor_version)]
        if len(entries) != 1 or entries[0].get('receipt') is None:
            raise HandoffRejected('target_not_ready')
        entry = entries[0]
        r = read(entry['receipt'])
        if r.get('partition') != 'development':
            raise HandoffRejected('target_partition_identity')
        if (r['schema'] != 'a-to-k-frozen-actor-v1' or r['actor_id'] != admission.actor_id
                or r['source_id'] != admission.source_id or r['version'] != actor_version
                or r['target_family'] != doc['target_family'] or r['base_model'] != doc['base_model']
                or r['model_contract'] != doc['model_contract']
                or r['actor_certificate'] != admission.actor_certificate.as_dict()
                or r['m_a_native'] != admission.m_a_native.as_dict()
                or any(r.get(k) is not v for k, v in FLAGS.items())
                or r['calibration_only'] is not True or r['frozen'] is not True):
            raise HandoffRejected('target_receipt_identity')
        if not r['calibration_evidence'] or not r['independent_validation']:
            raise HandoffRejected('missing_projection_evidence')
        refs = [admission.contract.as_dict(), admission.actor_certificate.as_dict(),
                admission.m_a_native.as_dict(), doc['target_registry'], entry['receipt'],
                doc['base_model'], doc['model_contract'], r['m_k_actor'],
                r['head_neck_attachment'], r['mapping'], solver_config,
                *r['calibration_evidence'], *r['independent_validation']]
        geometry_version = actor_version
        if actor_version in ('v3.1','v3.2','v3.3'):
            # Projection version changes while all three geometry asset refs,
            # including paths, remain exactly those of the frozen v3 receipt.
            if (doc['reused_geometry_contract']['sha256'] != '396629475cf3963f4dfc9b63c0cb4799142f73f656c18638b63393c1436ca138'
                    or read(solver_config).get('v3_contract') != doc['reused_geometry_contract']):
                raise HandoffRejected(actor_version.replace('.','_')+'_geometry_authority_changed')
            previous = read(doc['reused_geometry_contract'])
            old_registry = read(previous['target_registry'])
            old_entries = [e for e in old_registry['actors'] if
                           (e['source_id'], e['actor_id'], e['version']) ==
                           (admission.source_id, admission.actor_id, 'v3')]
            if (doc.get('geometry_version') != 'v3' or r.get('geometry_version') != 'v3' or len(old_entries) != 1
                    or r.get('v3_geometry_evidence') != old_entries[0]['receipt']):
                raise HandoffRejected(actor_version.replace('.','_')+'_geometry_reuse_identity')
            old_receipt = read(old_entries[0]['receipt'])
            if (old_receipt['actor_id'] != r['actor_id'] or old_receipt['version'] != 'v3'
                    or any(r[k] != old_receipt[k] for k in ('m_k_actor', 'head_neck_attachment', 'mapping',
                                                          'actor_certificate', 'm_a_native', 'model_contract', 'base_model'))):
                raise HandoffRejected(actor_version.replace('.','_')+'_geometry_reuse_identity')
            refs.extend([doc['reused_geometry_contract'], previous['target_registry'], old_entries[0]['receipt']])
            geometry_version = 'v3'
        checked = tuple(AssetRef.checked(v) for v in refs)
        attachment = read(r['head_neck_attachment'])
        mapping = read(r['mapping'])
        _audit_attachment_mapping(attachment, mapping, r, geometry_version)
        _audit_target(r['m_k_actor'], doc, r)
        hashes = dict(zip(CACHE_FIELDS, [admission.actor_certificate.sha256,
            admission.m_a_native.sha256, r['m_k_actor']['sha256'],
            r['head_neck_attachment']['sha256'], r['mapping']['sha256'],
            admission.contract.sha256, solver_config['sha256']]))
        key = cache_key(actor_id=admission.actor_id, actor_version=actor_version, **hashes)
        return FrozenActor(admission, actor_version, AssetRef(**entry['receipt']),
                           AssetRef(**r['m_k_actor']), AssetRef(**r['head_neck_attachment']),
                           AssetRef(**r['mapping']), AssetRef(**solver_config), key, checked)
    except HandoffRejected:
        raise
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise HandoffRejected('target_evidence_invalid', str(exc)) from exc


def request_actor(contract_ref, source_id, actor_id, motion_id, *, actor_version, solver_config):
    """Reject sealed/unready actors before opening any actor model or evidence."""
    doc = load_contract(contract_ref)
    part = partition_of(doc, source_id, actor_id)
    if part == 'heldout_test':
        raise HandoffRejected('heldout_test_sealed')
    if part != 'development':
        raise HandoffRejected('uncertified_source_or_actor')
    registry = read(doc['target_registry'])
    entries = [r for r in registry['actors'] if (r['source_id'], r['actor_id'], r['version']) ==
               (source_id, actor_id, actor_version)]
    if len(entries) != 1 or entries[0].get('receipt') is None:
        raise HandoffRejected('target_not_ready')
    admission = authorize_source(contract_ref, source_id, actor_id, motion_id)
    return load_actor(admission, actor_version=actor_version, solver_config=solver_config)


@contextmanager
def readonly_actor(actor, *, output_paths=()):
    actor.verify_unchanged()
    for path in output_paths:
        actor.check_output(path)
    try:
        yield actor  # Immutable refs only; no OSIM mutator or writer is exposed.
    finally:
        actor.verify_unchanged()
