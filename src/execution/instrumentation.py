"""Insert pure recording statements; stripping them must reproduce the science AST."""
import ast
import copy
import functools
import inspect
import json
from pathlib import Path

from . import decision_trace as trace

FUNCTIONS={
 'velocity_extension_v2':{'compute_features','validate_fold','scale_features','accepted_edges','select_additions'},
 'velocity_track_guard':{'evaluate_patches','screen_additions'},
 'run_existing_cleanup':{'partition'},
 'phase_space_cleanup':{'supported_core_mask','expand_from_core'},
 'g5_multiscale_original':{'features','grow','screen_regions'},
 'curvature_completion':{'strong_anchor_mask','fit_models','continue_selection'},
 'local_support_guard':{'supported_mask'},
 'pipeline':{'run_upstream','select'},
}

def source_function(function):
    return getattr(function,'__trace_source__',function)

def function_tree(function):
    if hasattr(function,'__trace_ast__'):return copy.deepcopy(function.__trace_ast__)
    return ast.parse(inspect.getsource(function))

def code(expression):return ast.parse(expression,mode='eval').body

def tagged(node):
    node._decision_recording=True
    return node

def call_statement(source):
    node=ast.parse(source).body[0]
    guarded=ast.With(items=[ast.withitem(context_expr=code("_trace.recording_guard('instrumentation','audit_hook')"),optional_vars=None)],body=[node])
    return tagged(ast.If(test=code('_trace.enabled()'),body=[guarded],orelse=[]))

def raw(stage,event,values=None,identity=None,meta=None):
    keywords=[ast.keyword(arg='identity',value=ast.Dict(keys=[ast.Constant(k) for k in (identity or {})],values=[code(v) for v in (identity or {}).values()])),
              ast.keyword(arg='meta',value=code(repr(meta or {})))]
    keywords += [ast.keyword(arg=k,value=code(v)) for k,v in (values or {}).items()]
    invocation=ast.Expr(value=ast.Call(func=code('_trace.record'),args=[ast.Constant(stage),ast.Constant(event)],keywords=keywords))
    guarded=ast.With(items=[ast.withitem(context_expr=code(f'_trace.recording_guard({stage!r},{event!r})'),optional_vars=None)],body=[invocation])
    return tagged(ast.If(test=code('_trace.enabled()'),body=[guarded],orelse=[]))

def decision(stage,event,expression,outcome=None,identity=None,extra=None,sense='accept_if_true'):
    expression=copy.deepcopy(expression if isinstance(expression,ast.AST) else code(expression))
    fields={};leaves=[]
    def visit(node):
        if isinstance(node,ast.BinOp) and isinstance(node.op,(ast.BitAnd,ast.BitOr)):
            visit(node.left);visit(node.right)
        elif isinstance(node,ast.BoolOp):
            for value in node.values:visit(value)
        elif isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.Invert,ast.Not)):
            visit(node.operand)
        elif isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr in ['any','all']:
            if node.args and isinstance(node.func.value,ast.Name) and node.func.value.id=='np':visit(node.args[0])
            else:
                i=len(leaves);text=ast.unparse(node);fields[f'condition_{i}']=text;leaves.append(dict(key=f'condition_{i}',expression=text))
        else:
            i=len(leaves);text=ast.unparse(node);fields[f'condition_{i}']=text
            leaf=dict(key=f'condition_{i}',expression=text)
            if isinstance(node,ast.Compare) and len(node.ops)==1:
                fields[f'lhs_{i}']=ast.unparse(node.left);fields[f'rhs_{i}']=ast.unparse(node.comparators[0])
                leaf.update(lhs=f'lhs_{i}',rhs=f'rhs_{i}')
            leaves.append(leaf)
    visit(expression)
    fields['outcome']=outcome or ast.unparse(expression)
    fields.update(extra or {})
    return raw(stage,event,fields,identity,dict(expression=ast.unparse(expression),sense=sense,conditions=leaves))

def target(node):
    if isinstance(node,ast.Assign):return ast.unparse(node.targets[0])
    if isinstance(node,ast.AugAssign):return ast.unparse(node.target)
    return ''

class AddHooks:
    def __init__(self,filename,function):self.filename=filename;self.function=function
    def hooks(self,node,before=False):
        f=self.function;n=target(node);compact=n.replace(' ','');out=[]
        def d(stage,event,expr=None,ident=None,extra=None,sense='accept_if_true'):
            out.append(decision(stage,event,node.value if expr is None else expr,n if isinstance(node,(ast.Assign,ast.AugAssign)) else None,ident,extra,sense))
        def r(stage,event,fields=None,ident=None,meta=None):out.append(raw(stage,event,fields,ident,meta))
        def ctx(**values):out.append(call_statement('_trace.set_context('+','.join(k+'='+v for k,v in values.items())+')'))
        if before:
            if f=='continue_selection' and isinstance(node,ast.If):
                text=ast.unparse(node.test)
                if text.startswith('anchors.sum()') or text.startswith('len(valid)'):
                    out.append(decision('continuation','early_gate_'+str(node.lineno),node.test,
                                        identity=dict(gate=repr(text)),sense='reject_if_true'))
            if f=='scale_features' and compact.strip('()').startswith('ga,'):ctx(fold=repr('A_to_B'))
            if f=='scale_features' and compact.strip('()').startswith('gb,'):ctx(fold=repr('B_to_A'))
            if f=='compute_features' and n=='output':ctx(query_row_id='row_ids[start:end]',requested_scale='k')
            if f=='compute_features' and compact.startswith('local[') and ("'support'" in n or "'seed'" in n):ctx(requested_scale='-1',fold=repr('all_scales'))
            if f=='select_additions' and compact.strip('()')=='left,right':
                out.append(call_statement("_trace.clear_context(phase='velocity_graph')"))
                r('velocity_fit','graph_node_map',dict(node_to_phase_row_id='nodes',features='f'),dict(graph='0'))
            if f=='evaluate_patches' and n=='radius':ctx(query_cell_id='query',requested_radius='requested')
            if f=='screen_additions' and n=='patch':
                r('track_guard','proposal_cell_map',dict(phase_row_id='ids',cell_id="cells['inverse'][ids]",xyz='np.asarray(xyz)[ids]',centers='centers'),dict(mapping='0'))
            if f=='select':
                phases={'anchors':('initial_anchor_screen','none'),'shared':('shared_gap_models','shared_gap_models'),
                        '(proposal,r1)':('continuation_pass1','shared_gap_models'),'(safe,rg)':('gap_pass','shared_gap_models'),
                        '(proposal,r2)':('continuation_pass2','continuation_pass2_models'),
                        '(selected,stats,local,bridge)':('local_guard','none')}
                key=compact
                if key in phases:
                    phase,collection=phases[key]
                    out.append(call_statement(f'_trace.clear_context(phase={phase!r},model_collection={collection!r})'))
            if f=='run_upstream' and n=='z':out.append(call_statement("_trace.clear_context(phase='recovery')"))
            if f=='screen_regions' and isinstance(node,ast.If) and 'len(ids)' in ast.unparse(node.test):
                r('recovery','region_prerequisite',dict(cell_ids='ids',cell_count='len(ids)',tracer_count='N',cells_pass='len(ids)>=20',tracers_pass='N>=100'),dict(region='a'))
                shadow=ast.parse("if len(ids)<20 or N<100:\n _trace.region_prerequisite('recovery','region_lengths_excluded',dict(region=a),sub,jj,ids,counts)").body[0]
                out.append(tagged(ast.If(test=code('_trace.enabled()'),body=[shadow],orelse=[])))
            if f=='accepted_edges' and n=='allowed' and isinstance(node,ast.AugAssign):
                out.append(decision('velocity_fit','closest_approved_link_inputs',node.value,
                                    identity=dict(query_node='np.arange(start,end)'),
                                    extra=dict(allowed_before='allowed',other_node='other')))
            if f=='strong_anchor_mask' and isinstance(node,ast.If):
                text=ast.unparse(node.test)
                if 'len(ids)' in text or 'len(cx)' in text:
                    out.append(decision('continuation','anchor_global_gate_'+str(node.lineno),node.test,identity=dict(gate=repr(text)),sense='reject_if_true'))
                elif 'np.quantile(d' in text:
                    out.append(decision('continuation','anchor_group_length',node.test,identity=dict(group='label'),extra=dict(cell_ids='jj')))
            if f=='fit_models' and n=='data':
                pass
            if f=='continue_selection' and n=='m':
                r('continuation','model_input_rows',dict(fitting_phase_row_id='np.flatnonzero(fitting)',anchor_phase_row_id='np.flatnonzero(anchors)'),dict(collection="_trace.context('model_collection','unlabelled')"))
            return out
        if f=='validate_fold' and n=='good':
            d('velocity_fit','fold_validation',extra=dict(validation_members='n_test',followers='n_follow',training_sigma='sigma',validation_sigma='cv_sigma'))
        elif f=='scale_features':
            if compact.strip('()').startswith('gb,'):ctx(fold=repr('both'))
            if n=='valid_model':d('velocity_fit','scale_model',extra=dict(sigma='sigma',evidence_fraction='fraction',training_a='na',training_b='nb'))
            if n=='strong':d('velocity_fit','strong_scale',extra=dict(sigma='sigma',fraction='fraction'))
        elif f=='compute_features':
            if n=='distinct':d('velocity_fit','distinct_scale',extra=dict(valid_neighbours='val.sum(axis=1)',previous_neighbours='available[:,:previous_k].sum(axis=1)'))
            if n=='use':d('velocity_fit','choose_scale',extra=dict(evidence='evidence',valid='good',strong='strong',distinct='distinct',sigma='sigma',fraction='frac'))
            if 'strong_scales'==n and isinstance(node,ast.AugAssign):
                d('velocity_fit','seed_scale_accumulation',node.value,extra=dict(strong_scales='strong_scales'))
            if compact.startswith('local[') and "'support'" in n:d('velocity_fit','support_any_scale')
            if compact.startswith('local[') and "'seed'" in n:d('velocity_fit','seed_confirmations',extra=dict(strong_scale_count='strong_scales'))
        elif f=='accepted_edges':
            ident=dict(query_node='np.arange(start,end)')
            if n=='allowed' and not isinstance(node,ast.AugAssign):d('velocity_fit','graph_link',ident=ident,extra=dict(other_node='other',source_node='left',distance='distance',tolerance_source='tol_i',tolerance_other='tol_j'))
            if n=='allowed' and isinstance(node,ast.AugAssign):r('velocity_fit','closest_approved_links',dict(allowed='allowed',other_node='other'),ident)
        elif f=='select_additions':
            if n=='extension':d('velocity_fit','anchored_component',ident=dict(component='label'),extra=dict(phase_row_id='full',anchors='anchors',novel='novel'))
            if n=='standalone':d('velocity_fit','standalone_component',ident=dict(component='label'),extra=dict(phase_row_id='full',seeds='seeds',extent='extent',axis_ratio='axis_ratio',local_shape='local_shape'))
            if n=='accepted':d('velocity_fit','component_or',ident=dict(component='label'))
        elif f=='evaluate_patches':
            if n=='ok':d('track_guard','scale_conditions',extra=dict(effective_radius='radius',center='x[query]+mean',axis='axis',width='width',score_inputs_axis='ar',contrast='contrast',offset='perp_offset'))
            if n=='n_pass' and isinstance(node,ast.AugAssign):d('track_guard','distinct_passing_scale',extra=dict(pass_count='n_pass',radius='radius',prior_radius='prior_radius'))
            if n=='use':d('track_guard','choose_scale',extra=dict(score='score',best_score='best_score',best_passing_score='best_pass_score',ok='ok'))
        elif f=='screen_additions':
            if compact.startswith('metrics[') and "'passes'" in n and isinstance(node,ast.AugAssign):
                d('track_guard','per_tracer_width',ident=dict(phase_row_id='ids'),extra=dict(normalized_offset='normalized',chosen_metrics='metrics'))
        elif f=='partition':
            ident=dict(phase_row_id="frame['phase_row_index'].to_numpy()")
            if n=='raw_core':d('cleanup','core_conditions',ident=ident)
            if n=='accepted':d('cleanup','removal_region',ident=dict(region="metrics['removal_region_id'].to_numpy()"))
            if n=='removed':d('cleanup','final_removal',ident=ident,extra=dict(candidate='candidate',region='labels'))
        elif f=='supported_core_mask':
            if n=='core_index':
                r('cleanup','support_population',dict(core_input_index='core_index',required_neighbours='support_neighbours',available_centres='len(core_index)'),dict(population='0'))
            if compact.startswith('supported['):
                out.append(decision('cleanup','other_core_centres','distance[:,-1]<=support_radius',identity=dict(core_input_index='core_index'),extra=dict(neighbour_distances='distance',other_count_capped='np.maximum((distance<=support_radius).sum(axis=1)-1,0)',row_map="_trace.context('cleanup_row_ids',np.arange(len(xyz)))")))
        elif f=='expand_from_core':
            if n=='expansion':d('cleanup','expansion_conditions',ident=dict(input_index='np.arange(len(xyz))'),extra=dict(supported_core='supported_core',row_map="_trace.context('cleanup_row_ids',np.arange(len(xyz)))"))
        elif f=='run_upstream':
            if n=='z':r('recovery','cell_and_row_map',dict(cleaned_phase_row_id='ids',particle_to_cell='inv',cell_count='n',cell_xyz='cx',cell_velocity='cv',protected_path_cells='oc',graph_group='groups'),dict(mapping='0'))
            if n=='passing':d('recovery','scale_conditions',ident=dict(cell_id='np.arange(len(cx))'),extra=dict(features='z',scales='np.asarray(m.SCALES)',evaluated='np.isfinite(z[:,:,0])'))
            if n=='seed':d('recovery','adjacent_scale_seed',ident=dict(cell_id='np.arange(len(cx))'),extra=dict(passing='passing',support='z[:,:,5]'))
        elif f=='features' and self.filename=='g5_multiscale_original':
            if n=='groups':r('recovery','feature_eligibility',dict(group_labels='labels',query_mask='query_mask',group_cell_counts='sizes',group_tracer_counts='particles',group_cells_pass='sizes>=20',group_tracers_pass='particles>=100',eligible_groups='groups'),dict(eligibility='0'))
        elif f=='grow':
            if n=='good':r('recovery','fill_seed_population',dict(seed_cell_ids='good',seed='seed',weak='weak',minimum_seeds='3',seed_population_pass='len(good)>=3'),dict(population='0'))
            if n=='compatible':d('recovery','fill_velocity',ident=dict(cell_id='cand'),extra=dict(nearest_seed_cell_id='good[near]',nearest_distances='d'))
            if compact.startswith('result[cand['):
                out.append(decision('recovery','fill_acceptance','(d[:,-1]<=3.)&compatible.all(1)',identity=dict(cell_id='cand'),extra=dict(nearest_seed_cell_id='good[near]',nearest_distances='d',compatible='compatible')))
        elif f=='screen_regions':
            if n=='accepted':d('recovery','region_lengths',ident=dict(region='a'),extra=dict(cell_ids='ids',cell_count='len(ids)',tracer_count='N',cell_length='length',tracer_length='mass_length',cells_pass='len(ids)>=20',tracers_pass='N>=100'))
        elif f=='strong_anchor_mask':
            if n=='mass':
                r('continuation','anchor_group_prerequisites',dict(group='np.arange(len(mass))',cells='n',tracers='mass',cells_pass='n>=20',tracers_pass="mass>=c.get('minimum_anchor_particles',200)",phase_row_id='ids',particle_to_cell='inv',cell_xyz='cx'),dict(groups='0'))
                out.append(call_statement('_trace.anchor_excluded_groups(graph,labels,n,mass,c)'))
        elif f=='fit_models':
            ident=dict(model_id='np.arange(start,start+b)')
            if n=='models' and isinstance(node.value,ast.DictComp):r('continuation','model_cell_population',dict(cell_xyz='cx',cell_velocity='cv'),dict(population='0'))
            if n=='allowed':d('continuation','model_cell_compatibility',ident=ident,extra=dict(neighbour_cell_id='idx',neighbour_distance='dist'))
            if n=='valid':d('continuation','model_validation',ident=ident,extra=dict(center='q',velocity='qv',width='width',velocity_residual='vwidth',span='span',train_count='train.sum(axis=1)',validation_count='validation.sum(axis=1)',alignment='alignment'))
            if n=='data':r('continuation','refitted_model_inputs',dict(center='q',velocity='qv',axis='axis',scale='scale',beta_x='bx',beta_v='bv',width='width',velocity_width='vwidth',tmin='lo',tmax='hi',valid='valid'),ident)
            if n=='good':d('continuation','gap_bin_members',ident=ident,extra=dict(bin_index='bins'))
            if n=="data['gap_mask']":d('continuation','gap_bins',ident=ident,extra=dict(occupancy='occupancy',left='left',right='right',gap_length='gap'))
        elif f=='continue_selection':
            if n=='candidate':r('continuation','candidate_eligibility',dict(phase_row_id='np.arange(len(x))',selected='selected',original='original',anchor='anchors',nearest_anchor_distance='near',anchor_distance_pass="near<=c['maximum_distance_from_original_kpc']",candidate='candidate'),dict(eligibility='0'))
            if n=='allowed':
                d('continuation','candidate_model_votes_gap' if isinstance(node,ast.AugAssign) else 'candidate_model_votes',
                  ident=dict(phase_row_id='ids',model_id='valid[ii]'),extra=dict(model_distance='distance',longitudinal='t',spatial_error='err',velocity_error='verr',alignment='alignment'))
            if compact.startswith('accepted['):d('continuation','vote_count',ident=dict(phase_row_id='ids'),extra=dict(votes='votes',actual_query_models='k'))
        elif f=='supported_mask':
            ident=dict(phase_row_id='jj')
            if n in ['consistent','left','right']:d('local_support',n,ident=ident,extra=dict(compatible_cells='allowed.sum(axis=1)',nearest_anchor_distance='d[:,0]'))
            if compact.startswith('good[') or compact.startswith('bridge['):d('local_support','acceptance' if compact.startswith('good[') else 'two_sided',ident=ident,extra=dict(nearest_anchor_distance='d[:,0]',left='left',right='right',consistent='consistent'))
        return out

    def body(self,nodes):
        result=[]
        for node in nodes:
            for attr in ['body','orelse','finalbody']:
                if hasattr(node,attr) and isinstance(getattr(node,attr),list):setattr(node,attr,self.body(getattr(node,attr)))
            if isinstance(node,ast.Try):
                for handler in node.handlers:handler.body=self.body(handler.body)
            result += self.hooks(node,True)+[node]+self.hooks(node,False)
        return result

class StripHooks(ast.NodeTransformer):
    def visit(self,node):
        if getattr(node,'_decision_recording',False):return None
        return super().visit(node)

def instrument_function(function,filename):
    original=source_function(function)
    tree=ast.parse(inspect.getsource(original));reference=copy.deepcopy(tree)
    transformer=AddHooks(filename,original.__name__)
    tree.body[0].body=transformer.body(tree.body[0].body)
    entry=[]
    if original.__name__=='compute_features':entry=[call_statement("_trace.clear_context(phase='local_velocity')")]
    elif original.__name__=='select_additions':entry=[call_statement("_trace.clear_context(phase='velocity_components')")]
    elif original.__name__=='evaluate_patches':entry=[call_statement("_trace.clear_context(phase='track_patches')")]
    elif original.__name__=='partition':entry=[call_statement("_trace.clear_context(phase='cleanup',cleanup_row_ids=frame['phase_row_index'].to_numpy())")]
    tree.body[0].body=entry+tree.body[0].body
    stripped=StripHooks().visit(copy.deepcopy(tree))
    assert ast.dump(stripped,include_attributes=False)==ast.dump(reference,include_attributes=False),original.__name__
    scope=original.__globals__;scope['_trace']=trace
    namespace={}
    exec(compile(ast.fix_missing_locations(tree),inspect.getsourcefile(original),'exec'),scope,namespace)
    result=namespace[original.__name__]
    functools.update_wrapper(result,original)
    result.__trace_source__=original;result.__trace_ast__=tree
    return result

def instrument_module(module):
    filename=Path(module.__file__).stem
    for name in FUNCTIONS.get(filename,set()):
        function=getattr(module,name,None)
        if function is not None and not hasattr(function,'__trace_source__'):
            setattr(module,name,instrument_function(function,filename))
    return module

def install_continuation(pipeline_module):
    import curvature_completion
    import local_support_guard
    for module in [pipeline_module,curvature_completion,local_support_guard]:instrument_module(module)
