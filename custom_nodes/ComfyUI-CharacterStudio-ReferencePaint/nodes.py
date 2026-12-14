"""ComfyUI node: Character Studio Reference Paint."""
import hashlib
import json
from io import BytesIO
from pathlib import Path

import numpy as np

import folder_paths
from . import paint_core
from .front_voxel import CharacterStudioFrontVoxelPaint, CharacterStudioFrontVoxelPaintV99

FILE_TYPES = 'FILE_3D_GLB,FILE_3D'


def _file_bytes(model):
    if (getattr(model, 'format', None) or 'glb') != 'glb':
        raise ValueError(f"A GLB model is needed, got {getattr(model, 'format', None)!r}")
    return model.get_bytes()


def _image_array(image):
    # ComfyUI IMAGE tensors are 0..1 floats, shape (batch, H, W, C).
    return np.asarray(image[0][..., :3].cpu().numpy(), np.float32) * 255.


class CharacterStudioReferencePaint:
    DESCRIPTION = ('Paints the merged head + body GLB from the four separated Stage 3 views (front, left, back, right): '
                   'the front view has priority (the side and back views never paint over it; grazing angles blend), '
                   'texels no view sees take the mesh native colour matched to the views, skin and hair get matte '
                   'materials and every material gets a detail normal map. Skin colour is measured at the nose. '
                   'A re-meshed model (no textures) takes its colour and metal from the optional texture_source, the '
                   'original textured TRELLIS mesh. Hair is segmented from TRELLIS texture only, independently of the references; '
                   'only reference hair may paint it, with hair-only 3D fill for rejected samples. '
                   'Writes report, native hair regions, hair masks and albedo previews to temp.')
    CATEGORY = 'Character Studio'
    RETURN_TYPES = ('FILE_3D_GLB', 'IMAGE', 'IMAGE')
    RETURN_NAMES = ('model_3d', 'alignment_review', 'alignment_overlay')
    FUNCTION = 'paint'
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'model_3d': (FILE_TYPES, {'tooltip': 'Merged head + body GLB (Character Studio Head / Body Align output).'}),
            'front_image': ('IMAGE', {'tooltip': 'Stage 3 front view on white: the character seen from its front (+Z).'}),
            'left_image': ('IMAGE', {'tooltip': "Stage 3 view on white of the character's left side (glTF +X). "
                                                 'Also tried mirrored; the better fit is used.'}),
            'back_image': ('IMAGE', {'tooltip': 'Stage 3 back view on white: the character seen from behind (-Z).'}),
            'right_image': ('IMAGE', {'tooltip': "Stage 3 view on white of the character's right side (glTF -X). "
                                                  'Also tried mirrored; the better fit is used.'}),
            'sharpness': ('FLOAT', {'default': 3.0, 'min': 1.0, 'max': 8.0, 'step': 0.1,
                                    'tooltip': 'Weight exponent |n.d|^sharpness for the side and back views.'}),
            'front_priority': ('BOOLEAN', {'default': True,
                                           'tooltip': 'Texels the front view sees are painted from the front view only.'}),
            'normal_strength': ('FLOAT', {'default': 1.0, 'min': 0.0, 'max': 3.0, 'step': 0.05,
                                          'tooltip': 'Multiplies the detail normal strength of every material.'}),
        }, 'optional': {
            'texture_size': ('INT', {'default': 0, 'min': 0, 'max': 8192, 'step': 256,
                                     'tooltip': '0 keeps each atlas size; otherwise atlases are resampled (quick tests).'}),
            'part_mode': (['full_character', 'bald_head', 'hair_only', 'headless_body', 'wardrobe_piece', 'wardrobe_ring', 'uncut_mpfb'],
                          {'default': 'full_character', 'tooltip': 'Isolated v10 parts use only their supplied four views. Keep full_character for legacy masked hair painting.'}),
            'back_detail_image': ('IMAGE', {'tooltip': 'Optional original turnaround back image: rear-only detail, preserving front and side projections.'}),
            'projection_policy': (['legacy', 'aligned_front_sides_back', 'flat_green_control', 'raw_front_on_green', 'ordered_uncut_mpfb', 'ordered_wardrobe_regions', 'ordered_thin_wardrobe'],
                                  {'default':'legacy', 'tooltip':'Align front facial landmarks, then lock front paint; sides, back and polar fills only claim gaps.'}),
            'uniform_front_scale': ('FLOAT', {'default':1.,'min':.75,'max':1.25,'step':.00001,
                                     'tooltip':'Uniform source-image scale in raw-front diagnostic; same multiplier horizontally and vertically.'}),
            'uniform_front_anchor_y': ('FLOAT', {'default':233.,'min':0.,'max':8192.,'step':1.,
                                     'tooltip':'Fixed y in source pixels around which both dimensions grow. Raw front diagnostic only.'}),
            'mpfb_shape_trial': ('STRING', {'default':'', 'multiline':True, 'tooltip':'Optional stock MPFB head shape controls and fixed front camera for this trial.'}),
            'mpfb_native_project': ('STRING', {'default': '', 'tooltip': 'Saved MPFB Blender project from the Stage 26 editor. Blank uses the stock automatic fit.'}),
            'mesh_fit_adjustments': ('STRING', {'default': '{}', 'tooltip': 'Optional Stage 26 offsets: size, width and height in percent, X/Y/Z in millimetres. Empty object uses automatic fit.'}),
            'front_eye_mask': ('MASK', {'tooltip': 'Eye openings detected in the front reference for texture fill.'}),
            'mpfb_depth_left': ('IMAGE', {'tooltip': 'Stage 61 left orthographic body reference from Stage 1, not the fitted mesh.'}),
            'mpfb_depth_right': ('IMAGE', {'tooltip': 'Stage 61 right orthographic body reference from Stage 1, not the fitted mesh.'}),
            'mpfb_depth_left_mask': ('IMAGE', {'tooltip': 'White foreground left silhouette aligned to the Stage 61 profile.'}),
            'mpfb_depth_right_mask': ('IMAGE', {'tooltip': 'White foreground right silhouette aligned to the Stage 61 profile.'}),
            'top_image': ('IMAGE', {'tooltip':'Direct top view, object front points down.'}),
            'bottom_image': ('IMAGE', {'tooltip':'Direct underside view, object front points up.'}),
            'texture_source': (FILE_TYPES, {'tooltip': 'Original textured mesh (Stage 7 merged) to copy colours and metal '
                                                       'from when model_3d was re-meshed.'}),
        }}

    @classmethod
    def IS_CHANGED(cls, mpfb_native_project="", **kwargs):
        # ComfyUI supplies None for a linked input during its cache check.
        # The editable file can have changed even though its path stayed the same.
        if mpfb_native_project is None:
            return float('NaN')
        if not mpfb_native_project:
            return ""
        try:
            return hashlib.sha256(Path(mpfb_native_project).read_bytes()).hexdigest()
        except OSError:
            return float('NaN')

    def paint(self, model_3d, front_image, left_image, back_image, right_image, sharpness, front_priority,
              normal_strength, texture_size=0, texture_source=None, back_detail_image=None, part_mode="full_character", top_image=None, bottom_image=None, projection_policy="legacy", uniform_front_scale=1., uniform_front_anchor_y=233., mpfb_shape_trial="", mesh_fit_adjustments="{}", mpfb_native_project="", front_eye_mask=None, mpfb_depth_left=None, mpfb_depth_right=None, mpfb_depth_left_mask=None, mpfb_depth_right_mask=None):
        from comfy_api.latest import Types

        raw = _file_bytes(model_3d)
        morph = None
        alignment_review = alignment_overlay = None
        config = {}
        profile_receipt = None
        if mpfb_shape_trial.strip():
            config=json.loads(mpfb_shape_trial)
            if config.get('mode') == 'measured_face_profile':
                import torch
                fitted,review,metrics=paint_core.mpfb_fit_face_profile(
                    raw,_image_array(front_image),_image_array(left_image),config['camera'],config.get('face_limits'))
                view=torch.from_numpy(np.asarray(review,dtype=np.float32)[None]/255.)
                print(f'[Character Studio] Stage 5 face profile: {metrics}',flush=True)
                return {'ui':{'cs_face_profile':[metrics]},
                        'result':(Types.File3D(BytesIO(fitted),file_format='glb'),view,torch.zeros((1,1,1,3)))}
            if config.get('mode') == 'ordered_six_view_voxel_fill':
                if part_mode != 'uncut_mpfb' or projection_policy != 'ordered_uncut_mpfb':
                    raise ValueError('Wrong settings for the six-view locked-front pipeline')
                morph={'six_voxel_fill':config}
            elif config.get('mode') == 'native_mpfb_sliders':
                editor=config['native_mpfb']
                schema=json.loads(Path(editor['catalog']).read_text(encoding='utf8'))
                pose=schema.get('pose',[]) if config.get('pose_fit_policy')=='native_mpfb_joints' else []
                if not config.get('native_wrist_pitch'):
                    pose=[r for r in pose if not r.get('distal')]
                elif not config.get('hand_plane_and_bust_curve'):
                    pose=[r for r in pose if r.get('distal') in (None,'wrist_pitch')]
                controls=schema['controls']+pose
                surface={r['id']:r for r in schema.get('surface_controls',[])}
                by_id={r['id']:r for r in controls}|surface
                settings=json.loads(mesh_fit_adjustments or '{}')
                requested=settings.get('mpfb_profile',{})
                if not isinstance(requested,dict) or requested.keys()-by_id.keys()-schema['aliases'].keys():
                    raise ValueError('Unknown native MPFB slider')
                weights={}
                for key,value in requested.items():
                    if isinstance(value,bool) or not isinstance(value,(int,float)) or not np.isfinite(value):
                        raise ValueError(f'Invalid native MPFB value: {key}')
                    for target in schema['aliases'].get(key,[key]):
                        field=by_id[target]
                        bounds=(field['min'],field['max']) if settings.get('mpfb_operation')=='auto' else (
                            field.get('manual_min',field['min']),field.get('manual_max',field['max']))
                        if not bounds[0]<=value<=bounds[1]:
                            raise ValueError(f'Native MPFB value out of range: {key} ({bounds[0]} to {bounds[1]})')
                        weights[target]=float(value)
                # Detailed left/right controls take precedence over migrated summary presets.
                weights.update({k:float(v) for k,v in requested.items() if k in by_id})
                yaw=weights.pop('surface/breast_yaw_degrees',0.)
                lift_key='surface/chest_rigid_lift_mm'
                upper_key='surface/upper_chest_depth_mm'
                lift=weights.pop(lift_key,0.)
                upper=weights.pop(upper_key,0.)
                round_key='surface/chest_roundness_mm'
                rounding=weights.pop(round_key,0.)
                rib_key='surface/ribcage_lift_mm'
                ribs=weights.pop(rib_key,0.)
                chest_enabled=config.get('chest_profile_alignment')=='rigid_core_v1'
                if not chest_enabled and (lift or upper or ribs or rounding):
                    raise ValueError('Chest alignment is not enabled in this graph.')
                project=Path(mpfb_native_project or editor['template']).resolve()
                projects=Path(editor['character_root']).resolve()
                if mpfb_native_project and (not project.is_relative_to(projects)
                        or project.name!='MPFB_Editable.blend' or project.parent.name!='Stage026'):
                    raise ValueError('Choose the saved editable MPFB body for this project')
                original=raw
                reference=_image_array(front_image)
                auto=settings.get('mpfb_operation')=='auto'
                # No hidden auto proportion changes. Only Blender morphs, followed by
                # a reported uniform registration used by the existing paint projection.
                measured=None
                if auto:
                    from scipy import ndimage
                    def outline(image, guide=None):
                        if guide is not None:
                            f=guide[...,0]>127
                        else:
                            bg=np.median(np.concatenate((image[0],image[-1],image[:,0],image[:,-1])),axis=0)
                            f=np.max(np.abs(image-bg),axis=-1)>7.
                        f=ndimage.binary_closing(f,iterations=1)
                        labels,count=ndimage.label(f); sizes=np.bincount(labels.ravel());sizes[0]=0
                        if not count:raise ValueError('Stage 3 reference has no complete silhouette')
                        return ndimage.binary_fill_holes(labels==sizes.argmax())
                    def samples(mask, view):
                        y,x=np.where(mask)
                        y0,y1=int(y.min()),int(y.max()); H=y1-y0
                        if H<mask.shape[0]*.6:raise ValueError('Stage 3 reference must show the whole character')
                        centre=(int(x.min())+int(x.max()))*.5
                        result=[]
                        for f in np.linspace(.017,.983,57):
                            row=np.flatnonzero(mask[round(y1-H*f)])
                            if row.size>1:result.extend([[view,float(f),'left',(centre-row[0])/H],
                                                         [view,float(f),'right',(row[-1]-centre)/H]])
                        return result
                    head_reference=[]
                    features=samples(outline(reference),'front')
                    sources=['Stage 3 Qwen front: full left and right outline edges']
                    try:
                        if any(x is None for x in (mpfb_depth_left,mpfb_depth_right,mpfb_depth_left_mask,mpfb_depth_right_mask)):
                            raise ValueError('Side views or masks unavailable')
                        left,right,ml,mr=map(_image_array,(mpfb_depth_left,mpfb_depth_right,mpfb_depth_left_mask,mpfb_depth_right_mask))
                        L,d1=paint_core._mpfb_side_reference(left,-1,ml,nose_to_neck=True)
                        R,d2=paint_core._mpfb_side_reference(right,1,mr,nose_to_neck=True)
                        if min(d1,d2)<.008:raise ValueError('Side orientation could not be confirmed in both profiles')
                        if any(abs(L[k]-R[k])>.025 for k in L):raise ValueError('Side widths disagree on major landmarks')
                        lf=samples(outline(left,ml),'left');rf=samples(outline(right,mr),'right')
                        features.extend(lf+rf)
                        if config.get('native_head_profile_fit')=='position_then_depth':
                            head_profiles=[]
                            for name, image, guide in (('left',left,ml),('right',right,mr)):
                                mask=outline(image,guide)
                                yy,xx=np.where(mask)
                                top,bottom=int(yy.min()),int(yy.max())
                                height=bottom-top
                                centre=(float(xx.min())+float(xx.max()))*.5
                                for f in (.882,.893,.904,.915,.926,.937,.948,.959,.970):
                                    hits=np.flatnonzero(mask[round(bottom-height*f)])
                                    if len(hits)<height*.045 or hits[-1]-hits[0]>height*.22:
                                        continue
                                    if len(hits)<.90*(hits[-1]-hits[0]+1):
                                        continue
                                    head_profiles.extend(((name,f,'left',(centre-hits[0])/height),
                                                          (name,f,'right',(hits[-1]-centre)/height)))
                            left_rows={r[1]:r[3] for r in head_profiles if r[0]=='left' and r[2]=='left'}
                            right_rows={r[1]:r[3] for r in head_profiles if r[0]=='right' and r[2]=='right'}
                            matched=left_rows.keys()&right_rows.keys()
                            if len(matched)>=7 and max(abs(left_rows[k]-right_rows[k]) for k in matched)<.003:
                                head_reference=[r for r in head_profiles if r[1] in matched]
                        sources.append('Stage 3 Qwen left and right: each full front and back contour, scored independently')
                    except ValueError as exc:
                        raise ValueError(f'Exact fit needs both valid Stage 3 sides: {exc}') from exc
                    measured={'features':features,'references':sources,'separate_face_shape':bool(config.get('separate_face_shape'))}
                    if chest_enabled:
                        # Preserve chosen shape; auto adjusts placement with the separate bounded local surface fields.
                        measured['chest_form_held']=[r['id'] for r in controls if
                            r['id'].startswith('breast/') or r['id'] in (
                            'phenotype/cupsize','phenotype/firmness','torso/measure-bust-circ-decr-incr',
                            'torso/measure-underbust-circ-decr-incr','torso/measure-frontchest-dist-decr-incr',
                            'torso/torso-muscle-pectoral-decr-incr')]
                        chest_rows=[]
                        for name,image,mask in (('left',left,ml),('right',right,mr)):
                            im=outline(image,mask)
                            y,x=np.where(im);lo,hi=y.min(),y.max();hh=hi-lo;mid=(x.max()+x.min())*.5
                            for f in np.linspace(.651,.797,37):
                                hit=np.flatnonzero(im[round(hi-hh*f)])
                                if len(hit)<.036*hh or len(hit)<.92*(hit[-1]-hit[0]+1):continue
                                chest_rows.extend(((name,float(f),'left',(mid-hit[0])/hh),
                                                   (name,float(f),'right',(hit[-1]-mid)/hh)))
                        if chest_rows:measured['native_chest_shape_curve']=chest_rows
                    if head_reference: measured['head_profile']=head_reference
                    if config.get('pose_fit_order')=='detected_pose_then_shape':
                        # Detect the visible center of the two outstretched arms in front;
                        # both side profiles contribute lower-body centers below the arms.
                        front=outline(reference)
                        yf,xf=np.where(front); top,bottom=int(yf.min()),int(yf.max())
                        H=bottom-top; mid=(int(xf.min())+int(xf.max()))*.5
                        observations=[]
                        for tag,sign,edge in [('arm_left',1,int(xf.max())),('arm_right',-1,int(xf.min()))]:
                            for f in (.42,.49,.56,.63,.70,.77,.84,.90):
                                col=round(mid+(edge-mid)*f)
                                ys=np.flatnonzero(front[:,col]);ys=ys[(ys>=top+.1*H)&(ys<=top+.32*H)]
                                if len(ys)<4:raise ValueError('Front T-pose arm centerline cannot be detected: '+tag)
                                observations.append([tag,f,(bottom-(ys[0]+ys[-1])*.5)/H])
                        for tag,mask in [('left',outline(left,ml)),('right',outline(right,mr))]:
                            ym,xm=np.where(mask);t,b=int(ym.min()),int(ym.max()); hh=b-t
                            midx=(int(xm.min())+int(xm.max()))*.5
                            for f in (.12,.18,.24,.30,.36,.42,.48,.54):
                                xs=np.flatnonzero(mask[round(b-hh*f)])
                                if len(xs)<4:raise ValueError('Side pose centerline cannot be detected: '+tag)
                                observations.append([tag,f,((xs[0]+xs[-1])*.5-midx)/hh])
                        measured.update(pose_order='detected_pose_then_shape',pose_observations=observations,reference_height_px=H)
                        if config.get('limb_section_refinement')=='native_front_sections':
                            measured['limb_sections'],_=paint_core.mpfb_limb_section_reference(front)
                            sources.append('Stage 3 Qwen front: marked armpit, arm and inner-leg silhouette sections')
                        if config.get('regional_refinement')=='native_chest_hips':
                            measured['local_windows']={'chest':[.68,.756],'hips':[.47,.594]}
                            measured['regional_cap']=max(.15,min(.27,float(config.get('regional_native_cap',.15))))
                        if config.get('visible_fine_tune')=='distal_hand_and_chest':
                            hand_features={}
                            for tag,sign,edge in [('image_right',1,int(xf.max())),('image_left',-1,int(xf.min()))]:
                                reach=abs(edge-mid)
                                values=[reach/H]; bands=[]
                                for f in (.83,.89,.94,.97):
                                    col=round(mid+sign*reach*f)
                                    ys=np.flatnonzero(front[:,col])
                                    ys=ys[(ys>=top+.12*H)&(ys<=top+.36*H)]
                                    if len(ys)<3:break
                                    values.append((bottom-(ys[0]+ys[-1])*.5)/H)
                                    bands.append((ys[-1]-ys[0])/H)
                                if len(values)==5:
                                    hand_features[tag]=values+(bands if config.get('hand_plane_and_bust_curve') else [])
                            chest_features=[]
                            for view,M in [('front',front),('left',outline(left,ml)),('right',outline(right,mr))]:
                                yy,xx=np.where(M); y0,y1=int(yy.min()),int(yy.max());hh=y1-y0
                                center=(int(xx.min())+int(xx.max()))*.5
                                for f in np.linspace(.682,.729 if view=='front' else .757,18):
                                    runs=np.flatnonzero(M[round(y1-hh*f)])
                                    if view=='front' and len(runs):
                                        runs=min(np.split(runs,np.flatnonzero(np.diff(runs)>1)+1),
                                                 key=lambda g:abs(float(np.median(g))-center))
                                    if len(runs)>1:chest_features.extend([[view,float(f),'left',(center-runs[0])/hh],
                                                                         [view,float(f),'right',(runs[-1]-center)/hh]])
                            measured.update(hand_features=hand_features,chest_close_features=chest_features,
                                            fine_tune='distal_hand_and_chest',hand_plane=bool(config.get('hand_plane_and_bust_curve')))
                            if config.get('chest_bilateral_balance')=='equal_weight_profiles':
                                original_chest=[list(r) for r in chest_features]
                                def balance(rows):
                                    lookup={(v,f,k):a for v,f,k,a in rows}
                                    for row in rows:
                                        v,f,k,a=row
                                        if .68<=f<=.757:
                                            other=('right' if v=='left' else 'left' if v=='right' else 'front',
                                                   f,'right' if k=='left' else 'left')
                                            match=lookup.get(other)
                                            if match is not None:row[3]=(a+match)*.5
                                # Match same body heights before averaging mirrored profile edges.
                                # Do not modify, blur, or replace any saved reference image.
                                balance(features);balance(chest_features)
                                measured['chest_bilateral_balance']={
                                    'mode':'equal_weight_profiles','original_detail':original_chest}
                                sources.append('Chest only: equal-weight mirror-aligned left/right contours; original images unchanged')


                # Keep T-pose and explicit Blender edit behavior unchanged. For the
                # recognized A-pose, pose the native armature before mesh registration.
                a_pose_angle=paint_core.mpfb_a_pose_reference(reference) if not auto and not mpfb_native_project else None
                raw,native_report=paint_core.mpfb_load_native_body(
                    raw,project,editor['template'],editor['blender'],body_profile=weights,
                    native_catalog=controls,auto_measurements=measured,a_pose_angle=a_pose_angle)
                profile_receipt=native_report['body_profile']
                raw,fit_stats=paint_core.mpfb_automatic_width_fit(raw,reference,config['camera'],
                    preserve_native_shape=True,qwen_aligned_front=True,a_pose_angle=a_pose_angle)
                fit_stats['width_fit_status']='native_only'
                profile_receipt.update(operation='auto' if auto else 'manual',
                    registration=fit_stats['uniform_scale'], placement_offset=fit_stats['offset_world'],
                    front_overlap_iou=fit_stats['overlap_scaled'],width_fit_status='native_only',
                    depth_cm=paint_core.mpfb_body_depth(raw))
                if config.get('localized_inner_opening')=='visible_gap_guarded':
                    if auto and settings.get('local_inner_opening',True) is not False:
                        raw,opening=paint_core.mpfb_local_inner_opening(raw,reference,config['camera'])
                    else:
                        opening={'state':'off','reason':'Manual fit or option disabled','applied_lift_px':0}
                    profile_receipt['local_inner_opening']=opening
                before_contours=raw
                if auto and config.get('adaptive_contour_refinement')=='measured_torso_and_arms':
                    lock=None
                    if chest_enabled:
                        from . import glb_io
                        sd,sb=glb_io.read_glb(original)
                        st=glb_io.primitives(sd,sb)[0]
                        lw,uw,_=paint_core.mpfb_chest_alignment_weights(st['world'])
                        lock=np.maximum(np.clip(lw*3.,0.,1.),np.clip(uw*3.,0.,1.))
                    raw,refinement=paint_core.mpfb_refine_body_contours(
                        raw,reference,_image_array(mpfb_depth_left),_image_array(mpfb_depth_left_mask),config['camera'],lock)
                    profile_receipt['adaptive_contour_refinement']=refinement
                if config.get('native_eye_shape_fit')=='fixed_head_globes_only':
                    if auto and settings.get('native_eye_shape_fit',True) is not False and front_eye_mask is not None:
                        from . import glb_io
                        asset=(Path(folder_paths.get_input_directory())/config['native_eye_fit_asset']).resolve()
                        if not asset.is_relative_to(Path(folder_paths.get_input_directory()).resolve()) or asset.suffix.lower()!='.npz':
                            raise ValueError('Stage 4 eye asset must be a local ComfyUI input')
                        with np.load(asset,allow_pickle=False) as eyes:
                            spheres=dict(eyes.items())
                        doc,_=glb_io.read_glb(raw)
                        spheres.update(doc.get('extras',{}).get('cs_mpfb_eye_positions',{}))
                        em=np.asarray(front_eye_mask[0].cpu().numpy(),np.float32)
                        raw, eye_fit=paint_core.mpfb_fit_native_eye_openings(raw,em,config['camera'],spheres)
                    else:
                        eye_fit={'status':'off','reason':'Manual fit, eye fit disabled, or no reference eye mask.'}
                    profile_receipt['native_eye_shape_fit']=eye_fit
                if config.get('directional_body_mirror'):
                    try:
                        raw, symmetry = paint_core.mpfb_directional_body_mirror(
                            original, raw, config['directional_body_mirror'])
                    except ValueError as exc:
                        if not (auto and chest_enabled and before_contours is not raw and
                                'symmetry guard refused fit' in str(exc) and
                                config.get('native_eye_shape_fit')!='fixed_head_globes_only'):
                            raise
                        # The optional contour adjustment must not make directional symmetry fail.
                        # Retry the guarded mirror on the native fit instead of weakening the guard.
                        raw,symmetry=paint_core.mpfb_directional_body_mirror(
                            original,before_contours,config['directional_body_mirror'])
                        profile_receipt['adaptive_contour_refinement']={'status':'rejected',
                            'reason':'Optional contour adjustment would damage mirrored mesh.'}
                    profile_receipt['directional_body_mirror'] = symmetry
                    profile_receipt['depth_cm'] = paint_core.mpfb_body_depth(raw)
                    print(f'[Character Studio] Stage 26 directional body symmetry: {symmetry}',flush=True)
                yaw_key='surface/breast_yaw_degrees'
                if yaw_key in surface:
                    profile_receipt['default'][yaw_key]={'value':0.}
                    profile_receipt['before'][yaw_key]={'value':0.}
                    profile_receipt['applied'][yaw_key]={'value':yaw}
                    if yaw:
                        raw, yaw_receipt = paint_core.mpfb_chest_yaw(original, raw, yaw)
                        profile_receipt['chest_yaw']=yaw_receipt
                if chest_enabled:
                    masks=(_image_array(mpfb_depth_left_mask),_image_array(mpfb_depth_right_mask)) if auto else None
                    raw,chest=paint_core.mpfb_chest_alignment(original,raw,0. if auto else lift,
                        0. if auto else upper,masks,rib_mm=0. if auto else ribs,round_mm=0. if auto else rounding)
                    for key,name in ((round_key,'roundness_mm'),(lift_key,'lift_mm'),(upper_key,'upper_depth_mm'),(rib_key,'ribcage_lift_mm')):
                        for state in ('default','before'):profile_receipt[state][key]={'value':0.}
                        profile_receipt['applied'][key]={'value':chest[name]}
                    profile_receipt['chest_alignment']=chest
                    profile_receipt['depth_cm']=paint_core.mpfb_body_depth(raw)
                morph={'method':'native_mpfb_sliders','frozen_camera':config['camera'],
                        'body_profile':profile_receipt}
                alignment_review,alignment_overlay=paint_core.mpfb_front_fit_review(
                    reference,original,raw,raw,config['camera'],fit_stats,None)
                if config.get('automatic_fit_analysis') in ('marked_orthographic_v1','marked_orthographic_v2'):
                    prior=None
                    wanted=settings.get('review_previous_geometry')
                    if isinstance(wanted,str) and wanted:
                        old=Path(wanted).resolve()
                        if (not old.is_relative_to(projects) or old.parent.name!='Stage026' or
                            not old.name.startswith('BaseBald_MPFB_Flatter_Eyes_Flat_Green_') or old.suffix.lower()!='.glb'):
                            raise ValueError('Choose the previous Stage 4 geometry from this Character Studio project')
                        if old.is_file():prior=old.read_bytes()
                    alignment_review,analysis=paint_core.mpfb_marked_fit_analysis(
                        reference,_image_array(mpfb_depth_left),_image_array(mpfb_depth_right),
                        _image_array(mpfb_depth_left_mask),_image_array(mpfb_depth_right_mask),
                        prior,raw,config['camera'],old.name if prior else None,revision=config.get('analysis_workflow_revision',0),
                        limb_sections=config.get('automatic_fit_analysis')=='marked_orthographic_v2',
                        local_opening=profile_receipt.get('local_inner_opening'))
                    profile_receipt['alignment_analysis']=analysis
            elif config.get('mode') == 'automatic_width_after_scale':
                if part_mode != 'uncut_mpfb' or projection_policy != 'flat_green_control':
                    raise ValueError('Automatic width belongs on the uncut green control before front paint')
                reference = _image_array(front_image)
                original = raw
                native_report = None
                profile_raw = None
                fit_stats = None
                fit_upper = bool(config.get('fit_upper_contour'))
                qwen_aligned_front = bool(config.get('qwen_aligned_front'))
                preserve_head = bool(config.get('preserve_native_head'))
                adjustment = json.loads(mesh_fit_adjustments or '{}')
                if not isinstance(adjustment,dict):
                    raise ValueError('Stage 26 adjustments must be a JSON object')
                requested_profile = adjustment.pop('mpfb_profile', None)
                if requested_profile is not None:
                    requested_profile = paint_core.mpfb_normalize_profile(requested_profile)
                if mpfb_native_project or requested_profile is not None:
                    editor = config['native_mpfb']
                    project = Path(mpfb_native_project or editor['template']).resolve()
                    projects = Path(editor['character_root']).resolve()
                    if mpfb_native_project and (not project.is_relative_to(projects)
                            or project.name != 'MPFB_Editable.blend' or project.parent.name != 'Stage026'):
                        raise ValueError('Select the saved Stage 26 MPFB editor project')
                    native_raw, native_report = paint_core.mpfb_load_native_body(
                        raw, project, editor['template'], editor['blender'],
                        eye_body_fit=(reference, config['camera'], fit_upper, qwen_aligned_front) if preserve_head else None,
                        body_profile=requested_profile)
                    received_profile = native_report.pop('body_profile', None)
                    if requested_profile is not None:
                        profile_receipt = received_profile
                    if mpfb_native_project:
                        raw = native_raw
                        fit_stats = native_report.pop('automatic_body_fit', None)
                        native_report['automatic_body_fit_preserved'] = fit_stats is not None
                    else:
                        if requested_profile:
                            profile_raw = native_raw
                        native_report = None  # Keep the established stock front registration.
                if fit_stats is None:
                    raw, fit_stats = paint_core.mpfb_automatic_width_fit(
                        raw, reference, config['camera'], preserve_native_shape=native_report is not None,
                        fit_upper_contour=fit_upper, preserve_native_head=preserve_head,
                        profile_raw=profile_raw, qwen_aligned_front=qwen_aligned_front)
                fitted = raw
                morph={'method':'native_mpfb' if native_report is not None else 'automatic_width_after_scale',
                       'frozen_camera':config['camera'],'automated_width':fit_stats}
                if native_report is not None:
                    morph['native_mpfb'] = native_report
                if native_report is None and config.get('eye_windows'):
                    raw, eye_stats=paint_core.mpfb_trial_eye_geometry(raw,config['camera'],config['eye_windows'])
                    morph['eye_geometry_trial']=eye_stats
                if (mpfb_depth_left is None) != (mpfb_depth_right is None):
                    raise ValueError('Stage 26 depth needs both Stage 61 views')
                if config.get('depth_from_qwen') and any(x is None for x in (mpfb_depth_left,mpfb_depth_right,mpfb_depth_left_mask,mpfb_depth_right_mask)):
                    raise ValueError('Finish Stage 61 before Stage 26 to supply the left and right references')
                side_depth = None
                if mpfb_depth_left is not None:
                    raw, side_depth = paint_core.mpfb_fit_side_depth(
                        raw, _image_array(mpfb_depth_left), _image_array(mpfb_depth_right), requested_profile or (),
                        _image_array(mpfb_depth_left_mask) if mpfb_depth_left_mask is not None else None,
                        _image_array(mpfb_depth_right_mask) if mpfb_depth_right_mask is not None else None)
                    if profile_receipt is None:
                        profile_receipt = {}
                    morph['side_depth_fit'] = side_depth
                raw = paint_core.mpfb_manual_fit(raw, adjustment)
                if profile_receipt is not None:
                    profile_receipt.update({
                        'auto_changed_native_weights': False,
                        'depth_cm': paint_core.mpfb_body_depth(raw),
                        'depth_reference': side_depth,
                        'operation': 'manual' if requested_profile else 'front_fit',
                        'width_fit_status': fit_stats.get('width_fit_status', 'fitted'),
                        'width_fit_reason': fit_stats.get('width_fit_reason'),
                    })
                    morph['body_profile'] = profile_receipt
                if any(adjustment.values()):
                    fit_stats['manual_applied'] = True
                    morph['manual_fit'] = adjustment
                if config.get('alignment_review'):
                    fitted = paint_core.mpfb_manual_fit(fitted, adjustment)
                    alignment_review, alignment_overlay = paint_core.mpfb_front_fit_review(
                        reference, original, fitted, raw, config['camera'], fit_stats,
                        config.get('eye_windows') if native_report is None else None)
            elif config.get('mode') == 'uniform_full_body':
                if part_mode != 'uncut_mpfb' or projection_policy not in ('flat_green_control', 'raw_front_on_green'):
                    raise ValueError('Full-body registration only applies to the uncut front diagnostic')
                if 'resize' in config:
                    raw = paint_core.uniform_full_body_resize(raw, config['resize'], config['camera'], config.get('local_fit'))
                morph={'method':'uniform_full_body', 'frozen_camera':config['camera'],
                       'mesh_transform':config.get('resize')}
                if config.get('eye_windows'):
                    morph['eye_windows']=config['eye_windows']
                if config.get('front_edge_px'):
                    morph['front_edge_px']=float(config['front_edge_px'])
                if config.get('voxel_color_trial'):
                    if projection_policy != 'raw_front_on_green':
                        raise ValueError('Voxel colours only apply after the fitted green control')
                    morph['voxel_color_trial']=config['voxel_color_trial']
            else:
                if projection_policy != 'raw_front_on_green':
                    raise ValueError('MPFB targets here require raw front projection')
                root=Path(folder_paths.get_input_directory()).resolve()
                asset=(root/config['stock_delta_asset']).resolve()
                if not asset.is_relative_to(root) or asset.suffix.lower()!='.npz':
                    raise ValueError('Stock target data must be an NPZ under ComfyUI input')
                with np.load(asset,allow_pickle=False) as data:
                    raw,morph=paint_core.apply_mpfb_head_targets(raw,data,config['weights'])
                morph['frozen_camera']=config['camera']
        source_raw = _file_bytes(texture_source) if texture_source is not None else None
        images = {'front_image': _image_array(front_image), 'left_image': _image_array(left_image),
                  'back_image': _image_array(back_image), 'right_image': _image_array(right_image)}
        if (top_image is None) != (bottom_image is None):
            raise ValueError('Connect both polar views for six-view painting')
        if top_image is not None:
            images['top_image']=_image_array(top_image)
            images['bottom_image']=_image_array(bottom_image)
        # In isolated workflows this socket repeats the same back image to reserve
        # the legacy optional input. It is not an additional paint source.
        if part_mode != "full_character" and back_detail_image is not None and back_detail_image is not back_image:
            if back_detail_image.shape != back_image.shape or not bool((back_detail_image == back_image).all()):
                raise ValueError("Isolated paint cannot use a separate rear detail donor")
        detail_image = _image_array(back_detail_image) if back_detail_image is not None and part_mode == "full_character" else None
        if projection_policy in ('flat_green_control', 'raw_front_on_green'):
            images = {'front_image': images['front_image']}
        params = [float(sharpness), bool(front_priority), float(normal_strength), int(texture_size)]
        if part_mode != "full_character":
            params.append(part_mode)
        if projection_policy != 'legacy':
            params.append(projection_policy)
            if projection_policy == "raw_front_on_green":
                params.extend([float(uniform_front_scale),float(uniform_front_anchor_y)])
        digest = hashlib.sha256()
        digest.update(b'trellis-native-strict-hair-back-detail-v5')
        digest.update(raw)
        eye_mask = None
        if front_eye_mask is not None:
            eye_mask = np.asarray(front_eye_mask[0].cpu().numpy(), np.float32)
            digest.update(eye_mask.tobytes())
        rim_receipt = None
        if eye_mask is not None and config.get('native_eyelid_rim_fit') == 'measured_pinned_rims_v1' and json.loads(mesh_fit_adjustments or '{}').get('fit_eye_globes',True) is not False:
            from . import glb_io
            eye_root=Path(folder_paths.get_input_directory()).resolve()
            eye_asset=(eye_root/config['native_eye_spheres']).resolve()
            if not eye_asset.is_relative_to(eye_root):
                raise ValueError('The MPFB eye asset must be in the ComfyUI input folder')
            with np.load(eye_asset,allow_pickle=False) as fs:
                rim_spheres=dict(fs.items())
            eye_doc,_=glb_io.read_glb(raw)
            rim_spheres.update(eye_doc.get('extras',{}).get('cs_mpfb_eye_positions',{}))
            raw,rim_receipt=paint_core.mpfb_fit_eyelid_rims(raw,eye_mask,config['camera'],rim_spheres)
            digest.update(raw)
            print(f'[Character Studio] Measured local eyelid fit: {rim_receipt}',flush=True)
        if morph is not None: digest.update(mpfb_shape_trial.encode('utf8'))
        if source_raw is not None:
            digest.update(b'texture_source')
            digest.update(source_raw)
        for key in images:
            if key in ('top_image','bottom_image'): digest.update(key.encode('utf8'))
            digest.update(np.ascontiguousarray(images[key]).tobytes())
        if detail_image is not None:
            digest.update(b'back_detail_image')
            digest.update(np.ascontiguousarray(detail_image).tobytes())
        digest.update(json.dumps(params).encode('utf-8'))
        key = digest.hexdigest()[:16]
        subfolder = f'cs_reference_paint/{key}'
        folder = Path(folder_paths.get_temp_directory()) / subfolder
        folder.mkdir(parents=True, exist_ok=True)

        if morph is not None and config.get('front_mask_policy'):
            morph['front_mask_policy']=config['front_mask_policy']
        spheres_own_eyes = eye_mask is not None and bool(config.get('native_eye_spheres'))
        result = paint_core.paint(raw, images, sharpness=sharpness, front_priority=front_priority,
                                  normal_strength=normal_strength, texture_size=texture_size,
                                  texture_source=source_raw, back_detail_image=detail_image, part_mode=part_mode,
                                  projection_policy=projection_policy, uniform_front_scale=uniform_front_scale,
                                  uniform_front_anchor_y=uniform_front_anchor_y, mpfb_morph_report=morph, front_eye_mask=eye_mask if projection_policy!='flat_green_control' else None,
                                  spheres_own_eyes=spheres_own_eyes)
        report = result['report']
        if spheres_own_eyes:
            from . import glb_io
            settings = config['native_eye_spheres']
            root = Path(folder_paths.get_input_directory()).resolve()
            asset = (root / settings).resolve()
            if not asset.is_relative_to(root):
                raise ValueError('The MPFB eye asset must be in the ComfyUI input folder')
            with np.load(asset,allow_pickle=False) as eyes:
                native_spheres = dict(eyes.items())
            document, _ = glb_io.read_glb(raw)
            native_spheres.update(document.get('extras',{}).get('cs_mpfb_eye_positions',{}))
            if config.get('native_eye_shape_fit')=='fixed_head_globes_only':
                if json.loads(mesh_fit_adjustments or '{}').get('fit_eye_globes',True) is not False:
                    eye_raw,eye_fit=paint_core.mpfb_fit_native_eye_openings(raw,eye_mask,config['camera'],native_spheres)
                    eye_doc,_=glb_io.read_glb(eye_raw)
                    native_spheres.update(eye_doc.get('extras',{}).get('cs_mpfb_eye_positions',{}))
                else:
                    eye_fit={'status':'off','head_vertices_changed':0,'reason':'Locked-socket adjustment disabled.'}
            else:
                eye_fit=None
            native_spheres['camera'] = config['camera']
            native_spheres['texture_registration'] = config.get('native_eye_texture_registration','registered_front_camera')
            native_spheres['iris_center_policy'] = config.get('native_iris_center_policy','reference_crop_center')
            result['glb'], sphere_stats = paint_core._mpfb_add_spherical_eyes(
                result['glb'], images['front_image'], eye_mask, native_spheres)
            report['native_eye_geometry'] = sphere_stats
            if rim_receipt is not None:
                report['native_eyelid_rim_fit']=rim_receipt
                eye_doc,eye_blob=glb_io.read_glb(result['glb'])
                eye_doc.setdefault('extras',{})['cs_mpfb_eyelid_rim_fit']=rim_receipt
                result['glb']=glb_io._write(eye_doc,eye_blob,[])

            if eye_fit is not None:
                report['native_eye_shape_fit']=eye_fit
                eye_doc,eye_blob=glb_io.read_glb(result['glb'])
                eye_doc.setdefault('extras',{})['cs_mpfb_eye_shape_fit']=eye_fit
                result['glb']=glb_io._write(eye_doc,eye_blob,[])
        if profile_receipt is not None:
            result['glb'] = paint_core.mpfb_attach_profile(result['glb'],profile_receipt)
        import torch
        from PIL import Image

        if alignment_review is None and morph and morph.get('six_voxel_fill', {}).get('alignment_review'):
            alignment_review = Image.open(BytesIO(result['views_png'])).convert('RGB')
        review_tensor = (torch.from_numpy(np.asarray(alignment_review, dtype=np.float32) / 255.)[None]
                         if alignment_review is not None else torch.zeros((1, 1, 1, 3)))
        overlay_tensor = (torch.from_numpy(np.asarray(alignment_overlay,dtype=np.float32)/255.)[None]
                          if alignment_overlay is not None else torch.zeros((1,1,1,3)))
        outputs = (Types.File3D(BytesIO(result['glb']), file_format='glb'), review_tensor, overlay_tensor)
        (folder / 'views.png').write_bytes(result['views_png'])
        for index, png in enumerate(result['previews']):
            (folder / f'albedo-{index}.png').write_bytes(png)
        for index, png in enumerate(result['hair_masks']):
            (folder / f'hair-mask-{index}.png').write_bytes(png)
        for index, png in enumerate(result['segmentation_previews']):
            (folder / f'hair-regions-{index}.png').write_bytes(png)
        report['files'] = {'report': f'{subfolder}/report.json', 'views': f'{subfolder}/views.png',
                           'albedo': [f'{subfolder}/albedo-{i}.png' for i in range(len(result['previews']))],
                           'hair_masks': [f'{subfolder}/hair-mask-{i}.png' for i in range(len(result['hair_masks']))],
                           'hair_regions': [f'{subfolder}/hair-regions-{i}.png' for i in range(len(result['segmentation_previews']))]}
        (folder / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')

        # Ordered MPFB uses a locked atlas and reports explicit source ownership,
        # not the older segmentation-based coverage and skin statistics.
        if projection_policy == 'ordered_uncut_mpfb' and 'owners' in report:
            owners = report['owners']
            summary = ', '.join(f'{name}={count}' for name, count in owners.items())
            print(f'[Character Studio Reference Paint] Ordered MPFB UV atlas: {summary}', flush=True)
            return {'ui': {'cs_paint': [report],
                           'images': [{'filename': f'albedo-{i}.png', 'subfolder': subfolder, 'type': 'temp'}
                                      for i in range(len(result['previews']))]},
                    'result': outputs}

        skin = report['skin'] or {'rgb': 'not measured for an isolated part', 'samples': 0, 'radius_fraction': 0.0}
        prims = report['primitives']
        mean = lambda name: sum(p[name] for p in prims) / max(len(prims), 1)
        iou_text = ', '.join(f"{v['name']} {v['iou']:.2f}" + (' (mirrored)' if v['mirrored'] else '')
                             for v in report['views'])
        print(f"[Character Studio Reference Paint] IoU {iou_text}; skin {skin['rgb']} "
              f"({skin['samples']} texels, radius {skin['radius_fraction'] * 100:.1f}% of height); "
              f"front-painted {mean('front_painted') * 100:.1f}%, other {mean('other_painted') * 100:.1f}%, "
              f"hidden: spatial {mean('spatial_filled') * 100:.1f}%, native {mean('native_filled') * 100:.1f}%; "
              f"skin {report['masks']['skin_fraction_of_covered'] * 100:.1f}%, "
              f"hair {report['masks']['hair_fraction_of_covered'] * 100:.1f}% of covered; "
              f"backend {report['backend']}; {report['timings_s']['total']:.1f} s", flush=True)
        ts = report['texture_source']
        if ts is not None:
            print(f"[Character Studio Reference Paint] texture_source: {ts['texels']} texels, distance to the source "
                  f"median {ts['median_pct']:.2f}% / 95% {ts['p95_pct']:.2f}% of height", flush=True)
        for text in report['warnings']:
            print(f'[Character Studio Reference Paint] WARNING: {text}', flush=True)
        return {'ui': {'cs_paint': [report],
                       'images': [{'filename': f'albedo-{i}.png' if part_mode != 'full_character' else f'hair-regions-{i}.png',
                                   'subfolder': subfolder, 'type': 'temp'}
                                  for i in range(len(result['segmentation_previews']))]},
                'result': outputs}


NODE_CLASS_MAPPINGS = {'CharacterStudioReferencePaint': CharacterStudioReferencePaint,
                       'CharacterStudioFrontVoxelPaint': CharacterStudioFrontVoxelPaint,
                       'CharacterStudioFrontVoxelPaintV99': CharacterStudioFrontVoxelPaintV99}
NODE_DISPLAY_NAME_MAPPINGS = {'CharacterStudioReferencePaint': 'Character Studio Reference Paint',
                              'CharacterStudioFrontVoxelPaint': 'Character Studio Front Image to Voxels',
                              'CharacterStudioFrontVoxelPaintV99': 'Character Studio Front Image to Voxels v9.9'}


class CharacterStudioPixalSixView:
    CATEGORY='Character Studio/Geometry'
    DESCRIPTION='Condition the installed Pixal3D sampler on six orthographic orbit images without modifying the stock node.'
    RETURN_TYPES=('CONDITIONING','CONDITIONING')
    RETURN_NAMES=('positive','negative')
    FUNCTION='condition'
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': dict(clip_vision_model=('CLIP_VISION',),
            fov=('FLOAT',{'default':20.,'min':1.,'max':170.,'step':.01}),
            **{k:('IMAGE',) for k in ['front','left','back','right','top','bottom']}),
            'optional':{'padding_percent':('FLOAT',{'default':2.,'min':0.,'max':100.})}}
    def condition(self,clip_vision_model,fov,front,left,back,right,top,bottom,padding_percent=2.):
        import math, torch, comfy.utils
        from comfy_extras.nodes_trellis2 import _orbit_camera_to_world,_build_pixal3d_conditioning
        views=(front,left,back,right,top,bottom)
        sizes={int(v.shape[0]) for v in views}
        if len(sizes)!=1:raise ValueError('All six views must contain the same batch count')
        batch=sizes.pop()
        imgs=[]
        for im in views:
            if im.shape[-1]==4: im=im[...,:3]*im[...,3:4]
            if im.shape[1:3]!=(1024,1024):
                im=comfy.utils.common_upscale(im.movedim(-1,1),1024,1024,'lanczos','disabled').movedim(1,-1)
            imgs.append(im)
        theta=math.radians(float(fov))
        camera=_orbit_camera_to_world([0,90,180,270,0,0],[0,0,0,0,90,-90],
                   (1+float(padding_percent)/100)*.5/math.tan(theta/2))
        print('[Character Studio] Pixal3D uses six conditioning views per part',flush=True)
        res=_build_pixal3d_conditioning(clip_vision_model,torch.stack(imgs,dim=1).flatten(0,1),camera.repeat(batch,1,1),
            torch.full((batch*6,),theta),torch.ones(batch),num_views=6)
        return tuple(res.result)

NODE_CLASS_MAPPINGS['CharacterStudioPixalSixView']=CharacterStudioPixalSixView
NODE_DISPLAY_NAME_MAPPINGS['CharacterStudioPixalSixView']='Character Studio Pixal3D Six Views'
