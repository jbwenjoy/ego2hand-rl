"""Two additive development reward terms for finger/object and tool/work-surface relations."""
import numpy as np
import newton
import warp as wp


@wp.kernel
def _positions(body_q:wp.array(dtype=wp.transform),bodies:int,obj:int,
               tip_ids:wp.array(dtype=wp.int32),tip_offsets:wp.array(dtype=wp.vec3),
               point:wp.vec3,origin:wp.vec3,axes:wp.array(dtype=wp.vec3),
               values:wp.array2d(dtype=wp.vec3)):
    world,slot=wp.tid()
    base=world*bodies
    xf=body_q[base+obj]
    if slot<5:
        tip=wp.transform_point(body_q[base+tip_ids[slot]],tip_offsets[slot])
        values[world,slot]=wp.transform_point(wp.transform_inverse(xf),tip)
    else:
        rel=wp.transform_point(xf,point)-origin
        values[world,slot]=wp.vec3(wp.dot(rel,axes[0]),wp.dot(rel,axes[1]),wp.dot(rel,axes[2]))


@wp.kernel
def _loads(count:wp.array(dtype=wp.int32),s0:wp.array(dtype=wp.int32),s1:wp.array(dtype=wp.int32),
           p0:wp.array(dtype=wp.vec3),p1:wp.array(dtype=wp.vec3),normals:wp.array(dtype=wp.vec3),
           forces:wp.array(dtype=wp.spatial_vector),shapes:int,table:int,
           shape_groups:wp.array(dtype=wp.int32),patch:wp.vec3,radius:float,loads:wp.array2d(dtype=wp.float32)):
    i=wp.tid()
    if i>=count[0]:return
    a=s0[i]
    b=s1[i]
    if a<0 or b<0 or a//shapes!=b//shapes:return
    w=a//shapes
    a=a%shapes
    b=b%shapes
    other=int(-1)
    point=wp.vec3(0.0)
    if shape_groups[a]==-2:
        other=b
        point=p0[i]
    elif shape_groups[b]==-2:
        other=a
        point=p1[i]
    if other<0:return
    force=wp.max(0.0,-wp.dot(normals[i],wp.spatial_top(forces[i])))
    if other==table and wp.length(point-patch)<=radius:
        wp.atomic_add(loads,w,5,force)
    group=shape_groups[other]
    if group>=0:
        wp.atomic_add(loads,w,6,force)
        if group<5:wp.atomic_add(loads,w,group,force)


@wp.kernel
def _score(clock:wp.array(dtype=wp.int32),source:wp.array2d(dtype=wp.float32),frames:int,
           before:wp.array2d(dtype=wp.vec3),after:wp.array2d(dtype=wp.vec3),
           loads:wp.array2d(dtype=wp.float32),load_scale:float,dt:float,
           native_terms:wp.array(dtype=wp.float32),native_width:int,
           weights:wp.array(dtype=wp.float32),terms:wp.array(dtype=wp.float32),score:wp.array(dtype=wp.float32)):
    w=wp.tid()
    frame=wp.clamp(clock[w],0,frames-1)
    total= float(0.0)
    confidence=float(0.0)
    surface=float(0.0)
    for k in range(6):
        base=k*12
        c=source[frame,base+1]
        desired=wp.vec3(source[frame,base+3],source[frame,base+4],source[frame,base+5])
        velocity=wp.vec3(source[frame,base+9],source[frame,base+10],source[frame,base+11])
        err=after[w,k]-desired
        actual_v=(after[w,k]-before[w,k])/dt
        vel_err=actual_v-velocity
        load=wp.clamp(loads[w,k]/load_scale,0.0,1.0)
        if k<5:
            total+=c*wp.exp(-wp.dot(err,err)/0.0008-wp.dot(vel_err,vel_err)/0.08)*(0.25+0.75*load)
            confidence+=c
        else:
            v=wp.vec2(actual_v[0],actual_v[1])
            ref=wp.vec2(velocity[0],velocity[1])
            signed=wp.clamp(wp.dot(v,ref)/wp.max(0.000625,wp.dot(ref,ref)),-1.0,1.0)
            hand=wp.clamp(loads[w,6]/load_scale,0.0,1.0)
            surface=c*hand*load*signed*wp.exp(-wp.dot(err,err)/0.0032)
    finger=total/wp.max(1.0,confidence)
    off=w*(native_width+2)
    for j in range(native_width):
        terms[off+j]=native_terms[w*native_width+j]
    terms[off+native_width]=finger
    terms[off+native_width+1]=surface
    score[w]+=dt*(weights[native_width]*finger+weights[native_width+1]*surface)


@wp.kernel
def _alias_work_shapes(count:wp.array(dtype=wp.int32), source:wp.array(dtype=wp.int32),
                      mapping:wp.array(dtype=wp.int32), stride:int, target:wp.array(dtype=wp.int32)):
    i=wp.tid()
    if i<count[0]:
        raw=source[i]
        target[i]=raw
        if raw>=0:
            target[i]=(raw//stride)*stride+mapping[raw%stride]


@wp.kernel
def _filter_work_front(count:wp.array(dtype=wp.int32),first:wp.array(dtype=wp.int32),
                       second:wp.array(dtype=wp.int32),normals:wp.array(dtype=wp.vec3),
                       stride:int,work:int,front:wp.vec3,minimum_cos:float):
    i=wp.tid()
    if i<count[0]:
        a=first[i]
        b=second[i]
        cosine=wp.dot(normals[i],front)
        if a>=0 and a%stride==work and cosine<minimum_cos:
            first[i]=-1
        if b>=0 and b%stride==work and -cosine<minimum_cos:
            second[i]=-1


class RelationObjective:
    def __init__(self,env,reference,point,origin,basis,radius):
        self.native=env.objective
        self.env=env
        self.reference=reference
        self.term_names=(*self.native.term_names,"digit_object_relation","tool_surface_progress")
        self.terms=wp.zeros(env.world_count*len(self.term_names),dtype=wp.float32,device=env.device)
        self.score=self.native.score
        self.weights=wp.array([*self.native.weights.numpy(),2.,4.],dtype=wp.float32,device=env.device)
        self.load=wp.zeros((env.world_count,7),dtype=wp.float32,device=env.device)
        self.before=wp.zeros((env.world_count,6),dtype=wp.vec3,device=env.device)
        self.after=wp.empty_like(self.before)
        self.obj=env.scene.objects[0]
        self.body=self.obj.bodies[0].body_id
        flags=env.model.shape_flags.numpy()
        object_shapes=[s for s in self.obj.shapes.ids() if flags[s]&int(newton.ShapeFlags.COLLIDE_SHAPES)]
        if not object_shapes:
            raise ValueError("Expected collision shapes for the manipulated object")
        self.shapes=env.model.shape_count//env.world_count
        work_ids=getattr(env,"wuji_work_support_ids",None)
        self.work_mapping=None
        front=getattr(env,"wuji_work_front_normal",None)
        self.work_front=None if front is None else wp.vec3(*front)
        if work_ids is None:
            self.table_shape,=env.scene.support.shapes.ids()
        else:
            self.table_shape=work_ids[0]
            mapping=np.arange(self.shapes,dtype=np.int32)
            mapping[list(work_ids)]=self.table_shape
            self.work_mapping=wp.array(mapping,dtype=wp.int32,device=env.device)
            self.work_pairs=[wp.empty_like(env.contacts.rigid_contact_shape0) for _ in range(2)]
        hand=env.scene.layout.hand("right")
        groups=np.full(self.shapes,-1,dtype=np.int32)
        # -2 identifies all collision shapes on the object. The five digits
        # use 0..4 and the palm uses 5.
        groups[object_shapes]=-2
        for link in hand.link_geometry:
            k=5 if "palm" in link.link_name else next(i for i in range(5) if f"finger{i+1}_" in link.link_name)
            groups[list(link.shape_ids)]=k
        self.groups=wp.array(groups,dtype=wp.int32,device=env.device)
        self.point=wp.vec3(*point)
        self.radius=float(radius)
        self.scale=.1*float(env.model.body_mass.numpy()[self.body])*float(np.linalg.norm(env.model.gravity.numpy()[0]))
        tips=hand.fingertip_frames
        self.geometry=[env.model.body_count//env.world_count,self.body,
            wp.array([t.body_id for t in tips],dtype=wp.int32,device=env.device),
            wp.array([t.body_to_frame_pos for t in tips],dtype=wp.vec3,device=env.device),
            self.point,wp.vec3(*origin),wp.array(np.ascontiguousarray(basis.T),dtype=wp.vec3,device=env.device)]
        native_transition=env._transition
        def start():
            self.positions(env.state_0,self.before)
            native_transition()
        env._transition=start

    def positions(self,state,output):
        wp.launch(_positions,dim=(self.env.world_count,6),device=self.env.device,inputs=[state.body_q,*self.geometry],outputs=[output])

    def reset(self,mask):
        self.native.reset(mask)

    def set_weights(self,weights):
        self.native.set_weights({k:weights[k] for k in self.native.term_names})
        self.weights.assign(np.array([weights[k] for k in self.term_names],dtype=np.float32))

    def evaluate(self,state,timestep,terminated):
        self.native.evaluate(state,timestep,terminated)
        self.positions(state,self.after)
        self.load.zero_()
        c=self.env.contacts
        first,second=c.rigid_contact_shape0,c.rigid_contact_shape1
        if self.work_mapping is not None:
            for original,aliased in zip((first,second),self.work_pairs,strict=True):
                wp.launch(_alias_work_shapes,dim=c.rigid_contact_max,device=self.env.device,inputs=[
                    c.rigid_contact_count,original,self.work_mapping,self.shapes],outputs=[aliased])
            first,second=self.work_pairs
            if self.work_front is not None:
                wp.launch(_filter_work_front,dim=c.rigid_contact_max,device=self.env.device,inputs=[
                    c.rigid_contact_count,first,second,c.rigid_contact_normal,self.shapes,self.table_shape,
                    self.work_front,float(np.cos(np.deg2rad(15.)))])
        wp.launch(_loads,dim=c.rigid_contact_max,device=self.env.device,inputs=[
            c.rigid_contact_count,first,second,c.rigid_contact_point0,
            c.rigid_contact_point1,c.rigid_contact_normal,c.force,self.shapes,self.table_shape,
            self.groups,self.point,self.radius],outputs=[self.load])
        wp.launch(_score,dim=self.env.world_count,device=self.env.device,inputs=[
            timestep,self.reference,self.reference.shape[0],self.before,self.after,self.load,self.scale,self.env.frame_dt,
            self.native.terms,len(self.native.term_names),self.weights],outputs=[self.terms,self.score])
