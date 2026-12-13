"""Shared neutral humanoid skeleton and retargeting metadata (no animation)."""
PROFILE='mixamo_humanoid_v1'
PREFIX='mixamorig:'


def bone_specs(height=1.8,span=.88,arm_z=1.44,arm_depth=0):
    h=height;arm_z=max(.72*h,min(.85*h,arm_z));span=max(.38*h,span)
    items=[]
    def add(name,head,tail,parent=None,deform=True):
        items.append({'name':PREFIX+name,'head':tuple(head),'tail':tuple(tail),'parent':PREFIX+parent if parent else None,'deform':deform})
    hip=.53*h;spine_bottom=.58*h;chest=hip+(arm_z-hip)*.5;upper=hip+(arm_z-hip)*.78
    add('Hips',(0,0,hip),(0,0,spine_bottom))
    add('Spine',(0,0,spine_bottom),(0,0,chest),'Hips')
    add('Spine1',(0,0,chest),(0,0,upper),'Spine')
    add('Spine2',(0,0,upper),(0,0,arm_z),'Spine1')
    neck=max(.85*h,arm_z+.03*h)
    add('Neck',(0,0,neck),(0,0,.89*h),'Spine2')
    add('Head',(0,0,.89*h),(0,0,.975*h),'Neck')
    add('HeadTop_End',(0,0,.975*h),(0,0,h),'Head',False)
    for sign,side in [(1,'Left'),(-1,'Right')]:
        shoulder=.09*h;elbow=max(shoulder+.06*h,span*.50);wrist=span*.80;palm=span*.89
        point=lambda x,y=0,z=arm_z:(sign*x,y+arm_depth,z)
        add(side+'Shoulder',point(.025*h),point(shoulder),'Spine2')
        add(side+'Arm',point(shoulder),point(elbow),side+'Shoulder')
        add(side+'ForeArm',point(elbow),point(wrist),side+'Arm')
        add(side+'Hand',point(wrist),point(palm),side+'ForeArm')
        for finger,y,tip in [('Thumb',-.035*h,.96),('Index',-.02*h,.99),('Middle',-.004*h,1.),('Ring',.011*h,.99),('Pinky',.026*h,.97)]:
            start=wrist+.012*h if finger=='Thumb' else palm
            end=max(start+.025*h,span*tip)
            points=[point(start+(end-start)*i/3,y*(.5+i/6) if finger=='Thumb' else y,arm_z-(.005*h if finger=='Thumb' else 0)) for i in range(4)]
            for i in range(3):add(side+'Hand'+finger+str(i+1),points[i],points[i+1],side+'Hand' if i==0 else side+'Hand'+finger+str(i))
            last=points[-1];add(side+'Hand'+finger+'4',last,(last[0]+sign*.004*h,last[1],last[2]),side+'Hand'+finger+'3',False)
        x=sign*.062*h;knee=(sign*.068*h,0,.285*h);ankle=(sign*.075*h,0,.075*h)
        toes=(sign*.075*h,-.08*h,.028*h);tip=(sign*.075*h,-.135*h,.023*h)
        add(side+'UpLeg',(x,0,hip),knee,'Hips')
        add(side+'Leg',knee,ankle,side+'UpLeg')
        add(side+'Foot',ankle,toes,side+'Leg')
        add(side+'ToeBase',toes,tip,side+'Foot')
        add(side+'Toe_End',tip,(tip[0],tip[1]-.004*h,tip[2]),side+'ToeBase',False)
    return items


REQUIRED={item['name'] for item in bone_specs()}
PARENTS={item['name']:item['parent'] for item in bone_specs()}


def mapping():
    roles={'hips':'Hips','spine':'Spine','chest':'Spine1','upperChest':'Spine2','neck':'Neck','head':'Head'}
    for side in ['Left','Right']:
        for role,name in [('Shoulder','Shoulder'),('UpperArm','Arm'),('LowerArm','ForeArm'),('Hand','Hand'),('UpperLeg','UpLeg'),('LowerLeg','Leg'),('Foot','Foot'),('Toes','ToeBase')]:roles[side.lower()+role]=side+name
        for finger in ['Thumb','Index','Middle','Ring','Pinky']:
            for index,segment in enumerate(['Proximal','Intermediate','Distal'],1):roles[side.lower()+finger+segment]=side+'Hand'+finger+str(index)
    return {key:PREFIX+name for key,name in roles.items()}
