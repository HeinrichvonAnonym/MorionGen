"""Read processing fields omitted by Nimble's Python getters, without reading scores.

    Wire field identities follow dart/proto/SubjectOnDisk.proto (format <=4).
    Unknown fields are handled by protobuf, not by a hand-written binary decoder.
"""
from pathlib import Path
import struct
import hashlib
import xml.etree.ElementTree as ET
import math

from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

from .common import save_json, sha256


def header_class():
    file=descriptor_pb2.FileDescriptorProto(name='x_b3d_audit.proto',package='x_b3d_audit',syntax='proto2')
    def message(name,fields):
        msg=file.message_type.add(name=name)
        for label,number,kind,repeated,type_name in fields:
            field=msg.field.add(name=label,number=number,type=kind,label=3 if repeated else 1)
            if type_name:field.type_name='.x_b3d_audit.'+type_name
    # Field type constants: int32=5, float=2, double=1, string=9, message=11.
    message('Pass',[('type',1,5,False,None),('lowpass_cutoff_frequency',10,2,False,None),
                    ('lowpass_filter_order',11,5,False,None),('force_plate_cutoff',12,2,True,None),
                    ('acc_minimizing_regularization_weight',13,2,False,None),('acc_minimizing_force_regularization_weight',14,2,False,None)])
    message('Trial',[('name',1,9,False,None),('trial_length',3,5,False,None),('trial_timestep',4,1,False,None),
                     ('passes',5,11,True,'Pass'),('original_name',10,9,False,None)])
    message('GlobalPass',[('type',1,5,False,None),('model',2,9,False,None)])
    message('Header',[('num_trials',2,5,False,None),('trials',9,11,True,'Trial'),('version',10,5,False,None),
                      ('passes',5,11,True,'GlobalPass'),
                      ('href',11,9,False,None),('notes',12,9,False,None),('height_m',14,1,False,None),('mass_kg',15,1,False,None)])
    pool=descriptor_pool.DescriptorPool();pool.Add(file)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName('x_b3d_audit.Header'))


def audit(path,destination):
    path=Path(path)
    with path.open('rb') as handle:
        size=struct.unpack('<q',handle.read(8))[0]
        if not 0<size<64*1024**2:raise ValueError('Invalid B3D header size')
        raw=handle.read(size)
        if len(raw)!=size:raise ValueError('Incomplete B3D header')
    header=header_class()();header.ParseFromString(raw)
    if header.version>4 or (header.num_trials and header.num_trials!=len(header.trials)):
        raise ValueError('Unsupported B3D format or header mismatch')
    rows=[]
    for trial in header.trials:
        passes=[]
        for p in trial.passes:
            values={};invalid=[]
            for field,value in p.ListFields():
                value=list(value) if field.is_repeated else value
                if isinstance(value,float) and not math.isfinite(value):
                    invalid.append(field.name);value=None
                if isinstance(value,list):
                    if any(isinstance(x,float) and not math.isfinite(x) for x in value):invalid.append(field.name)
                    value=[x if not isinstance(x,float) or math.isfinite(x) else None for x in value]
                values[field.name]=value
            cutoff=values.get('lowpass_cutoff_frequency');order=values.get('lowpass_filter_order')
            if cutoff is not None and not 0<cutoff<.5/trial.trial_timestep:invalid.append('lowpass_cutoff_frequency')
            if order is not None and not 0<order<=12:invalid.append('lowpass_filter_order')
            values['invalid_or_nonfinite_source_fields']=sorted(set(invalid));passes.append(values)
        rows.append(dict(name=trial.name,original_name=trial.original_name,frames=trial.trial_length,dt=trial.trial_timestep,passes=passes))
    models=[]
    for p in header.passes:
        root=ET.fromstring(p.model);bodies=root.findall('.//BodySet/objects/Body')
        models.append(dict(type=p.type,model_sha256=hashlib.sha256(p.model.encode()).hexdigest(),
            mass_kg=sum(float(b.findtext('mass')) for b in bodies),
            bodies=[dict(name=b.attrib['name'],mass_kg=float(b.findtext('mass')),inertia=b.findtext('inertia'),mass_center=b.findtext('mass_center')) for b in bodies],
            constraints=[x.tag for x in root.findall('.//ConstraintSet/objects/*')]))
    result=dict(source=str(path),source_sha256=sha256(path),format_version=header.version,href=header.href,notes=header.notes,
                models=models,
                height_m=header.height_m,mass_kg=header.mass_kg,trials=rows,
                schema_source='https://github.com/keenon/nimblephysics/blob/master/dart/proto/SubjectOnDisk.proto',
                interpretation='Absent protobuf fields remain absent; absence does not mean a measured cutoff of zero')
    save_json(destination,result);return result
