"""Reuse completed science after proven infrastructure-only source updates."""
from pathlib import Path
import ast
import copy
import hashlib
import json

from .frame_cache import sha
from .publish import atomic_json


def science_ast(path):
    tree=ast.parse(Path(path).read_text())
    class ResumeSyntax(ast.NodeTransformer):
        def visit_Call(self,node):
            self.generic_visit(node)
            if (isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name)
                    and node.func.value.id=='old' and node.func.attr=='get' and len(node.args)==2
                    and isinstance(node.args[0],ast.Constant) and node.args[0].value=='resume_recipe'):
                return node.args[1]
            return node
    # Normalize only the receipt lookup we changed. Main, globals, selection,
    # catalogue and export code must otherwise have identical ASTs.
    tree=ResumeSyntax().visit(tree)
    tree.body=[node for node in tree.body if not (isinstance(node,ast.FunctionDef) and node.name=='recipe')]
    return hashlib.sha256(ast.dump(tree,include_attributes=False).encode()).hexdigest()


def verify_outputs(work,value):
    return bool(value.get('outputs')) and all((work/name).is_file() and sha(work/name)==digest for name,digest in value['outputs'].items())


def updated_execution_recipe(native,desired,previous):
    if sha(native/'src/pipeline.py')!=previous['files']['runner']['sha256']:
        raise ValueError('Native runner no longer matches its receipt; refusing automatic reuse')
    if science_ast(native/'src/pipeline.py')!=science_ast(desired/'src/pipeline.py'):
        raise ValueError('Scientific pipeline functions changed; completed halo will not be silently rerun or reused')
    revised=copy.deepcopy(previous)
    revised.setdefault('trace_debug',False);revised['trace_schema_version']=2
    for key,item in previous['files'].items():
        path=item['path'];infra=path.startswith('src/execution/') or key=='runner'
        if not infra and sha(desired/path)!=item['sha256']:
            raise ValueError('Scientific input/config/source changed: '+path)
        if infra:revised['files'][key]['sha256']=sha(desired/path)
    for file in (desired/'src/execution').glob('*.py'):
        name=file.relative_to(desired).as_posix();revised['files'][name]=dict(path=name,sha256=sha(file))
    return revised


def prepare_completed(native,desired,dry_run=False):
    """Attest new execution hashes only after checking every scientific input."""
    native=Path(native);desired=Path(desired);migrated=[]
    for done in sorted((native/'results/run_001').glob('Halo_*/completion.json')):
        value=json.loads(done.read_text());previous=value.get('resume_recipe',value['recipe'])
        if not verify_outputs(done.parent,value):raise ValueError('Completed native output hash mismatch: '+str(done.parent))
        revised=updated_execution_recipe(native,desired,previous)
        value['resume_recipe']=revised
        value['infrastructure_reuse']=dict(scientific_functions_ast_sha256=science_ast(desired/'src/pipeline.py'),
                                           original_recipe_preserved=True,outputs_hash_verified=True)
        if not dry_run:atomic_json(done,value)
        migrated.append(done.parent.name)
    return migrated


def prepare_incomplete(native,desired,dry_run=False):
    """Migrate only execution hashes for interrupted halos; retain all checkpoints."""
    native=Path(native);desired=Path(desired);migrated=[]
    for meta in sorted((native/'results/run_001').glob('Halo_*/recipe.json')):
        if (meta.parent/'completion.json').is_file():continue
        previous=json.loads(meta.read_text())
        revised=updated_execution_recipe(native,desired,previous)
        if revised!=previous and not dry_run:
            original=meta.with_name('recipe_before_recording_fix.json')
            if not original.exists():atomic_json(original,previous)
            atomic_json(meta,revised)
        migrated.append(meta.parent.name)
    return migrated


def verified_completed(work,current=None):
    work=Path(work);done=work/'completion.json'
    if not done.is_file():return False
    value=json.loads(done.read_text());recipe=value.get('resume_recipe',value['recipe'])
    if current is not None and recipe!=current:return False
    if current is None:
        project=Path(__file__).resolve().parents[2]
        for item in recipe['files'].values():
            if sha(project/item['path'])!=item['sha256']:return False
    return verify_outputs(work,value)
