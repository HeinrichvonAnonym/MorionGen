"""Immutable user-signed X4.2 configurations; no confirmation-time selection."""
import hashlib
import json
from pathlib import Path
from .s8_core2a_v3_predict import predict_arrays

MANIFEST_SHA256='1db509aa873b1d6d54b86b868842f30ddf080614db98023873b3550df99b8ab8'
CONFIGURATIONS=(('legacy',0.),('minimum_contact_wrench',.0001),('minimum_joint_moment_temporal',.0001),('physics',0.))


def validate_manifest(path,expected=MANIFEST_SHA256):
    payload=Path(path).read_bytes()
    if hashlib.sha256(payload).hexdigest()!=expected:raise ValueError('immutable_frozen_manifest_changed')
    return json.loads(payload)


def predict(z,mass,height,configurations=CONFIGURATIONS):
    if tuple(configurations)!=CONFIGURATIONS:raise ValueError('not_the_user_frozen_configuration_set')
    return predict_arrays(z,mass,height,configurations=CONFIGURATIONS,mu=.8,f_floor=.005)
