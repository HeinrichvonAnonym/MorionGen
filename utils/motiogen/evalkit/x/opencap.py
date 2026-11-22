"""Independent OpenCap lab adapter using source load declarations, never Han axes."""
from pathlib import Path
import re
import time
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np

from .common import save_json, sha256
from .storage import read_text
from .wrench import WrenchSeries


def load_from_zip(archive, subject, trial):
    prefix = f'LabValidation_withoutVideos/{subject}/'
    mot = prefix+f'ForceData/{trial}_forces.mot'
    xml = prefix+f'OpenSimData/Mocap/ID/{trial}_setup_externalLoads.xml'
    with ZipFile(archive) as z:
        times, labels, values, header = read_text(z.read(mot).decode('utf-8-sig'))
        declaration = ET.fromstring(z.read(xml))
    force=[];moment=[];point=[];contacts=[]
    def vector(identifier):
        return values[:, [labels.index(identifier+a) for a in 'xyz']]
    for external in declaration.findall('.//ExternalForce'):
        if external.findtext('force_expressed_in_body') != 'ground' or external.findtext('point_expressed_in_body') != 'ground':
            raise ValueError('OpenCap load declaration requires an additional audited frame transform')
        f = vector(external.findtext('force_identifier')); p = vector(external.findtext('point_identifier'))
        m = vector(external.findtext('torque_identifier'))
        force.append(f);point.append(p);moment.append(m)
        contacts.append(dict(id=external.attrib['name'], body=external.findtext('applied_to_body'), kind='foot',
            support='source_lab_force_plate', assignment_evidence=xml,
            plane_normal=[0.,1.,0.], plane_point_m=[0.,0.,0.]))
    force=np.stack(force,axis=1);point=np.stack(point,axis=1);moment=np.stack(moment,axis=1)
    fv=np.isfinite(force).all(-1);mv=np.isfinite(moment).all(-1)&np.isfinite(point).all(-1)
    # This adapter exposes source-valid COP (>20N). Formal loaded masks use BW and
    # pre-registered source evidence, never the prediction's contact amplitude.
    loaded=fv & mv & (force[...,1]>=20.)
    series=WrenchSeries(times,force,moment,point,fv,mv,contacts,
        dict(dataset='opencap', subject=subject, original_trial=trial, source_mot=mot, source_load_setup=xml,
             units_evidence='published SI OpenSim ForceData and source external-load setup',
             layer='provided_lab_per_foot_processed', clock='native force file seconds; no delay search',
             qualification='pending_stage_coverage_processing_and_reference_audit'),point.copy(),moment.copy(),loaded,loaded).validate()
    return series


def inventory(archive, destination, limit=None):
    archive=Path(archive);start=time.monotonic()
    with ZipFile(archive) as z:
        names=z.namelist()
        trials=sorted((m.group(1),m.group(2),n) for n in names if
            (m:=re.fullmatch(r'LabValidation_withoutVideos/(subject\d+)/ForceData/(.+)_forces\.mot',n)))
        rows=[]
        for subject,trial,name in trials[:limit]:
            prefix=f'LabValidation_withoutVideos/{subject}/'
            action=('walk' if trial.startswith('walking') else 'squat' if trial.startswith('squats') else
                    'sit_to_stand' if trial.startswith('STS') else 'drop_jump' if trial.startswith('DJ') else
                    'static' if trial.startswith('static') else 'unknown')
            condition=('trunk_sway' if trial.startswith('walkingTS') else
                       'increased_trunk_flexion' if trial.startswith('STSweakLegs') else
                       'reduced_left_loading' if 'Asym' in trial else 'natural')
            row=dict(dataset='opencap',subject=subject,original_id=subject+':'+trial,segment_id=subject+':'+trial,
                action=action,condition=condition,
                condition_evidence='https://doi.org/10.1371/journal.pcbi.1011462, Validation experimental protocol; source file labels',
                eligibility='pending_source_audit',reason='reference processing, events and full active-contact coverage not certified', source=name)
            try:
                text=z.read(name).decode('utf-8-sig');t,labels,a,header=read_text(text)
                row.update(force_frames=len(t),native_time_start=float(t[0]),native_time_end=float(t[-1]),
                    native_rate_hz=float(1/np.median(np.diff(t))), channels=labels,
                    third_channel_nonzero=bool(np.any(np.abs(a[:,[i for i,l in enumerate(labels) if l.startswith('3_ground_force_v')]])>1e-6)))
                row['reference_ik']=prefix+f'OpenSimData/Mocap/IK/{trial}.mot'
                row['reference_ik_present']=row['reference_ik'] in names
                row['load_setup_present']=prefix+f'OpenSimData/Mocap/ID/{trial}_setup_externalLoads.xml' in names
                if row['load_setup_present']:
                    series=load_from_zip(archive,subject,trial)
                    row['declared_applied_bodies']=[c['body'] for c in series.contacts]
            except Exception as exc:
                row.update(eligibility='source_read_failure',reason=type(exc).__name__+': '+str(exc))
            rows.append(row)
    result=dict(dataset='OpenCap lab validation', archive=str(archive), archive_sha256=sha256(archive),
        source_record_count=len(trials), audited_records=len(rows), inventory=rows, elapsed_s=time.monotonic()-start,
        history='All ten subjects overlap prior Uhlrich2023 experiments; confirmation only, not unseen-subject blind validation',
        no_predictions_run=True)
    save_json(destination,result);return result
