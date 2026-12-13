"""Position-consistent humanoid skinning, including conservative fused hands."""
import math

def distance(point,start,end):
    delta=tuple(b-a for a,b in zip(start,end));offset=tuple(p-a for p,a in zip(point,start))
    factor=max(0,min(1,sum(a*b for a,b in zip(offset,delta))/max(sum(v*v for v in delta),1e-12)))
    return math.sqrt(sum((p-a-factor*d)**2 for p,a,d in zip(point,start,delta)))

def smooth(value):
    value=max(0,min(1,value));return value*value*(3-2*value)

def weights_for_point(point,specs,height,articulate_fingers=True):
    bones={b['name'].split(':')[-1]:b for b in specs if b['deform']}
    side='Left' if point[0]>=0 else 'Right';x=abs(point[0])
    wrist=abs(bones[side+'Hand']['head'][0]);arm_z=bones[side+'Arm']['head'][2]
    hand_region=x>wrist-.045*height and abs(point[2]-arm_z)<.16*height
    if hand_region and not articulate_fingers:
        amount=smooth((x-wrist+.035*height)/(.07*height))
        return {bones[side+'ForeArm']['name']:1-amount,bones[side+'Hand']['name']:amount}
    candidates=list(bones.values())
    if not articulate_fingers:candidates=[b for b in candidates if not any(f in b['name'] for f in ['Thumb','Index','Middle','Ring','Pinky'])]
    if point[2]>arm_z+.055*height and x<.18*height:
        candidates=[bones[name] for name in ['Spine2','Neck','Head']]
    if x>.06*height and abs(point[2]-arm_z)<.14*height:
        # Shoulder/arm vertices must not follow the head, opposite arm or fingers.
        allowed={'Spine1','Spine2',side+'Shoulder',side+'Arm',side+'ForeArm',side+'Hand'}
        if articulate_fingers and hand_region:allowed.update(n for n in bones if n.startswith(side+'Hand'))
        candidates=[b for name,b in bones.items() if name in allowed]
    nearest=sorted(((b['name'],distance(point,b['head'],b['tail'])) for b in candidates),key=lambda pair:pair[1])[:4]
    weights={name:1/max(value,height*.012)**3 for name,value in nearest}
    # The upper deltoid/armour cap should follow the humerus as a unit. A broad
    # transition toward the clavicle prevents the cap being pulled into the torso.
    if .055*height<x<abs(bones[side+'ForeArm']['head'][0]) and arm_z+.006*height<point[2]<arm_z+.055*height:
        amount=smooth((x-.055*height)/(.035*height))*smooth((point[2]-arm_z)/(.025*height))
        total=sum(weights.values());weights={n:w/total*(1-amount) for n,w in weights.items()}
        arm=bones[side+'Arm']['name'];weights[arm]=weights.get(arm,0)+amount
    largest=sorted(weights.items(),key=lambda pair:pair[1],reverse=True)[:4]
    total=sum(w for _,w in largest)
    return {name:weight/total for name,weight in largest if weight/total>1e-8}

def finger_branches(vertices,edges,wrist,palm):
    """Count distal connected branches, welding UV duplicates by position."""
    results=[]
    for sign in [1,-1]:
        selected={i for i,p in enumerate(vertices) if p[0]*sign>palm}
        parent={i:i for i in selected};positions={}
        def find(i):
            while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
            return i
        def join(a,b):parent[find(a)]=find(b)
        for i in selected:
            key=tuple(round(c,5) for c in vertices[i])
            if key in positions:join(i,positions[key])
            else:positions[key]=i
        for a,b in edges:
            if a in selected and b in selected:join(a,b)
        groups={}
        for i in selected:groups.setdefault(find(i),[]).append(vertices[i])
        results.append(sum(1 for pts in groups.values() if len(pts)>=4 and max(p[0]*sign for p in pts)-palm>(palm-wrist)*.18))
    return results

def smooth_shoulders(vertices,edges,weights,height,arm_z,iterations=18):
    """Smooth connected shoulder weights, including coincident UV seam copies."""
    groups={};indices=[]
    for point in vertices:
        key=tuple(round(float(c),5) for c in point)
        if key not in groups:groups[key]=len(groups)
        indices.append(groups[key])
    count=len(groups);adjacent=[set() for _ in range(count)];members=[[] for _ in range(count)]
    for i,index in enumerate(indices):members[index].append(i)
    for a,b in edges:
        a,b=indices[a],indices[b]
        if a!=b:adjacent[a].add(b);adjacent[b].add(a)
    values=[dict(weights[ids[0]]) for ids in members]
    active=[i for i,ids in enumerate(members) if .035*height<abs(vertices[ids[0]][0])<.22*height and abs(vertices[ids[0]][2]-arm_z)<.10*height]
    for _ in range(iterations):
        updated={}
        for i in active:
            if not adjacent[i]:continue
            result={name:weight*.35 for name,weight in values[i].items()}
            for other in adjacent[i]:
                for name,weight in values[other].items():result[name]=result.get(name,0)+weight*.65/len(adjacent[i])
            updated[i]=result
        for i,result in updated.items():values[i]=result
    result=[]
    for i in indices:
        top=sorted(values[i].items(),key=lambda pair:pair[1],reverse=True)[:4];total=sum(w for _,w in top)
        result.append({name:weight/total for name,weight in top})
    return result
