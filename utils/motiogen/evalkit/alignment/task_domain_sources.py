"""Selective frozen-table reader: split labels before any task-row decode.

The user explicitly permits structural/raw-byte scanning of mixed JSON. Values
of non-development rows are never JSON-decoded, logged, or used to open files.
No historical batch module is imported (several parse held-out rows at import).
"""
import hashlib
import json
from pathlib import Path
import numpy as np


class SelectiveJSON:
    def __init__(self,path):
        self.path=Path(path);self.raw=self.path.read_bytes();self.decoded_development=0;self.non_development_skipped=0
        self.heldout_payload_decodes=0;self.selected_payload_spans=[];self.blocked_spans=[];self.decode_events=[];self.denied_payload_decodes=0

    def ws(self,i):
        while i<len(self.raw) and self.raw[i] in b' \t\r\n':i+=1
        return i

    def string_end(self,i):
        assert self.raw[i]==34;i+=1
        while i<len(self.raw):
            if self.raw[i]==92:i+=2
            elif self.raw[i]==34:return i+1
            else:i+=1
        raise ValueError('Unterminated JSON string')

    def end(self,i):
        i=self.ws(i);start=i
        if self.raw[i]==34:return self.string_end(i)
        if self.raw[i] not in (91,123):
            while i<len(self.raw) and self.raw[i] not in b',]} \r\n\t':i+=1
            if i==start:raise ValueError('Invalid JSON structure')
            return i
        stack=[93 if self.raw[i]==91 else 125];i+=1
        while stack:
            if self.raw[i]==34:i=self.string_end(i);continue
            if self.raw[i] in (91,123):stack.append(93 if self.raw[i]==91 else 125)
            elif self.raw[i] in (93,125):
                if self.raw[i]!=stack.pop():raise ValueError('Mismatched JSON delimiters')
            i+=1
        return i

    def value(self,span,kind='payload'):
        if kind=='payload' and any(span[0]<b and span[1]>a for a,b in self.blocked_spans):
            self.denied_payload_decodes+=1;raise PermissionError('Non-development payload decode denied')
        self.decode_events.append((span[0],span[1],kind))
        return json.loads(self.raw[slice(*span)])

    def fields(self,span=None):
        i=self.ws(0 if span is None else span[0]);assert self.raw[i]==123;i=self.ws(i+1);out={}
        while self.raw[i]!=125:
            stop=self.string_end(i);key=self.value((i,stop),'structure_key');i=self.ws(stop);assert self.raw[i]==58
            start=self.ws(i+1);stop=self.end(start)
            if key in out:raise ValueError('Duplicate structural key')
            out[key]=(start,stop);i=self.ws(stop)
            if self.raw[i]==44:i=self.ws(i+1)
            elif self.raw[i]!=125:raise ValueError('Invalid object delimiter')
        return out

    def elements(self,span):
        i=self.ws(span[0]);assert self.raw[i]==91;i=self.ws(i+1)
        while self.raw[i]!=93:
            stop=self.end(i);yield (i,stop);i=self.ws(stop)
            if self.raw[i]==44:i=self.ws(i+1)
            elif self.raw[i]!=93:raise ValueError('Invalid array delimiter')

    def development_arrays(self,span,header):
        split=header.index('split')
        for row in self.elements(span):
            values=list(self.elements(row))
            if len(values)!=len(header):raise ValueError('Row/header length mismatch')
            tag=self.value(values[split],'partition')  # sole allowed semantic read before admission
            if tag!='development':
                self.non_development_skipped+=1;self.blocked_spans.append(row);continue
            self.decoded_development+=1;self.selected_payload_spans.append(row)
            yield dict(zip(header,self.value(row)))

    def development_objects(self,span):
        for row in self.elements(span):
            fields=self.fields(row)
            if 'split' not in fields or self.value(fields['split'],'partition')!='development':
                self.non_development_skipped+=1;self.blocked_spans.append(row);continue
            self.decoded_development+=1;self.selected_payload_spans.append(row)
            yield self.value(row)

    def audit(self):
        forbidden=[(a,b) for a,b,k in self.decode_events if k=='payload' and any(a<y and b>x for x,y in self.blocked_spans)]
        if forbidden:raise AssertionError('Non-development field was decoded')
        return dict(path=str(self.path),sha256=hashlib.sha256(self.raw).hexdigest(),raw_structural_scan_authorized=True,
            development_rows_decoded=self.decoded_development,non_development_rows_skipped=self.non_development_skipped,
            heldout_payload_decodes=len(forbidden),blocked_payload_spans=len(self.blocked_spans),denied_payload_decodes=self.denied_payload_decodes,
            partition_decodes=sum(k=='partition' for _,_,k in self.decode_events))


def select_development(tasks_path,registration_path):
    registration=SelectiveJSON(registration_path);rf=registration.fields();files=registration.value(rf['files'])
    tasks=SelectiveJSON(tasks_path)
    if hashlib.sha256(tasks.raw).hexdigest()!=files['tasks']['sha256']:raise ValueError('Frozen task table changed')
    fields=tasks.fields();rows=tasks.fields(fields['rows']);header=tasks.value(rows['header'])
    selected=list(tasks.development_arrays(rows['data'],header));methods=tasks.fields(fields['methods']);specs={}
    for method in sorted({r['method'] for r in selected}):
        ms=tasks.fields(methods[method]);allowed={r['task'] for r in selected if r['method']==method}
        task_defs={}
        # Frozen generator emits task IDs in index order. Never decode an
        # unselected task definition just to discover its ID; selected ones
        # must confirm that invariant or this reader fails closed.
        for index,span in enumerate(tasks.elements(ms['tasks'])):
            if index not in allowed:tasks.blocked_spans.append(span);continue
            definition_fields=tasks.fields(span)
            if ('split_position' not in definition_fields or
                    tasks.value(definition_fields['split_position'],'partition')!='development'):
                tasks.blocked_spans.append(span)
                raise PermissionError('Development row references a non-development task definition; payload not decoded')
            task=tasks.value(span)
            if task['id']!=index:raise ValueError('Frozen task index/ID invariant changed')
            task_defs[index]=task
        if set(task_defs)!=allowed:raise ValueError('Missing authorized task definitions')
        specs[method]=dict(family=tasks.value(ms['family']),tasks=task_defs,
            conditions=tasks.value(ms['conditions']))
    return selected,specs,dict(registration=registration.audit(),tasks=tasks.audit(),
        excluded_task_definitions_decoded=0,paraphrase_catalog_decoded=False)


def row_key(row):return tuple(row[k] for k in ('method','task','seed','condition','text_level'))


def select_manifest(path,allowed_rows):
    reader=SelectiveJSON(path);fields=reader.fields();allowed={row_key(r) for r in allowed_rows}
    rows=list(reader.development_objects(fields['rows']))
    for row in rows:
        if tuple(row['inference_row']) not in allowed:raise PermissionError('Manifest row is not a frozen development task')
    return rows,reader.audit()


class DevelopmentTrajectoryReader:
    OLD='/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c95839/MorionGen'
    NEW='/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen'

    def __init__(self,rows):
        self.rows={r['id']:json.loads(json.dumps(r)) for r in rows};self.opened=[]
        if len(self.rows)!=len(rows) or any(r['split']!='development' for r in rows):raise ValueError('Explicit unique development rows required')

    def open(self,row):
        if row.get('split')!='development' or self.rows.get(row.get('id'))!=row:
            raise PermissionError('Non-development trajectory read rejected before file I/O')
        original=Path(row['source']);path=original.resolve()
        if any(s in str(path).lower() for s in ('held_out','held-out','heldout')):raise PermissionError('Sealed task path')
        old=str(path);new=self.NEW+old[len(self.OLD):] if old==self.OLD or old.startswith(self.OLD+'/') else old
        path=Path(new)
        if path.suffix!='.npz':path=path/'motion.npz'
        if not path.is_file():raise FileNotFoundError(str(path))
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if digest!=row['input_sha256']:raise ValueError('Registered development trajectory hash mismatch')
        with np.load(path,allow_pickle=False) as z:
            result={k:z[k] for k in ('joints','joint_names','fps','metadata_json')}
        meta=json.loads(str(result.pop('metadata_json')))
        if meta.get('units')!='m' or meta.get('axes')!='right-handed Z-up':raise ValueError('Unexpected canonical units/world')
        result['metadata']=meta
        self.opened.append(dict(row_id=row['id'],split='development',original=str(original),resolved=str(path),sha256=digest,
            relocation='explicit old-mount to current-mount; pinned bytes unchanged' if old!=new else None))
        return result
