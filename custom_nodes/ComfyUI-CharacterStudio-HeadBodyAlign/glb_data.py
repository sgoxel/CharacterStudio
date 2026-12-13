"""Read mesh data and replace one PNG, preserving all original mesh/PBR bytes."""
import copy,io,json,struct
import numpy as np

def read(raw):
    magic,version,length=struct.unpack_from('<III',raw)
    if magic!=0x46546c67 or version!=2 or length!=len(raw):raise ValueError('A valid embedded GLB is required')
    chunks=[];offset=12
    while offset<len(raw):
        size,kind=struct.unpack_from('<II',raw,offset);offset+=8;chunks.append((kind,raw[offset:offset+size]));offset+=size
    model=json.loads(chunks[0][1]);binary=next(value for kind,value in chunks if kind==0x004e4942)
    return model,binary,chunks

def accessor(model,binary,index):
    a=model['accessors'][index]
    if 'sparse' in a or a.get('normalized'):raise ValueError('Sparse or normalized geometry accessors are unsupported')
    v=model['bufferViews'][a['bufferView']]
    dtype=np.dtype({5126:'<f4',5125:'<u4',5123:'<u2',5121:'u1'}[a['componentType']])
    size={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4}[a['type']]
    return np.ndarray((a['count'],size),dtype=dtype,buffer=binary,
        offset=v.get('byteOffset',0)+a.get('byteOffset',0),
        strides=(v.get('byteStride',size*dtype.itemsize),dtype.itemsize)).copy()

def image_bytes(model,binary,index):
    image=model['images'][index]
    if 'bufferView' not in image:raise ValueError('The base colour image must be embedded')
    v=model['bufferViews'][image['bufferView']];o=v.get('byteOffset',0)
    return binary[o:o+v['byteLength']]

def geometry(model,binary):
    import trimesh.transformations as transforms
    verts=[];uvs=[];tris=[];normals=[];images=set();offset=0
    def visit(index,parent):
        nonlocal offset
        node=model['nodes'][index]
        if 'matrix' in node:local=np.array(node['matrix']).reshape(4,4).T
        else:
            q=node.get('rotation',[0,0,0,1]);local=transforms.quaternion_matrix([q[3],*q[:3]])
            local[:3,:3]=local[:3,:3]@np.diag(node.get('scale',[1,1,1]));local[:3,3]=node.get('translation',[0,0,0])
        world=parent@local
        if 'mesh' in node:
            if node.get('skin') is not None:raise ValueError('Apply the face before rigging')
            for part in model['meshes'][node['mesh']]['primitives']:
                if part.get('mode',4)!=4:raise ValueError('Only triangle meshes are supported')
                a=part['attributes'];v=accessor(model,binary,a['POSITION']).astype(float)
                v=v@world[:3,:3].T+world[:3,3]
                # glTF Y-up -> the local projection coordinate system, Z-up.
                verts.append(v[:,[0,2,1]]*np.array([1,-1,1]))
                if 'NORMAL' not in a or 'TEXCOORD_0' not in a:raise ValueError('The baked mesh needs normals and UVs')
                n=accessor(model,binary,a['NORMAL'])@np.linalg.inv(world[:3,:3])
                normals.append(n[:,[0,2,1]]*np.array([1,-1,1]))
                uv=accessor(model,binary,a['TEXCOORD_0']);uv[:,1]=1-uv[:,1];uvs.append(uv)
                tris.append(accessor(model,binary,part['indices']).reshape(-1,3)+offset);offset+=len(v)
                texture=model['materials'][part['material']]['pbrMetallicRoughness']['baseColorTexture']
                if texture.get('texCoord',0)!=0 or texture.get('extensions'):raise ValueError('Transformed base-colour UVs are unsupported')
                images.add(model['textures'][texture['index']]['source'])
        for child in node.get('children',[]):visit(child,world)
    for index in model['scenes'][model.get('scene',0)]['nodes']:visit(index,np.eye(4))
    if len(images)!=1:raise ValueError('Use the Approved single-atlas low-poly mesh, before rigging')
    v=np.concatenate(verts);t=np.concatenate(tris);u=np.concatenate(uvs);n=np.concatenate(normals)
    if len(t)>50000:raise ValueError('Connect the game-ready low-poly output, not the high-poly master (maximum 50,000 triangles)')
    return v,t,u,n,next(iter(images))

def replace_image(model,binary,chunks,index,image):
    from PIL import Image
    result=copy.deepcopy(model);stream=io.BytesIO();Image.fromarray(image).save(stream,format='PNG')
    payload=stream.getvalue();start=(len(binary)+3)//4*4
    data=binary+b'\0'*(start-len(binary))+payload
    result['bufferViews'].append({'buffer':0,'byteOffset':start,'byteLength':len(payload)})
    result['images'][index]={'bufferView':len(result['bufferViews'])-1,'mimeType':'image/png'}
    result['buffers'][0]['byteLength']=len(data)
    document=json.dumps(result,separators=(',',':')).encode();document+=b' '*((-len(document))%4)
    data+=b'\0'*((-len(data))%4)
    out=[(0x4e4f534a,document),(0x004e4942,data)]+[(k,v) for k,v in chunks if k not in [0x4e4f534a,0x004e4942]]
    raw=b''.join(struct.pack('<II',len(v),k)+v for k,v in out)
    return struct.pack('<III',0x46546c67,2,len(raw)+12)+raw
