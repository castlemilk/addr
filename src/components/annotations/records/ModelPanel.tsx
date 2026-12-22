"use client";

import { useEffect, useRef, useState } from "react";
import { Minus, Plus, RotateCcw } from "lucide-react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import type { ReviewModel } from "../../../lib/records/studio";

function makeView(canvas:HTMLCanvasElement) {
  const renderer=new THREE.WebGLRenderer({canvas,antialias:true,alpha:true});
  renderer.setPixelRatio(Math.min(2,window.devicePixelRatio || 1));
  const scene=new THREE.Scene();
  const camera=new THREE.OrthographicCamera(-1,1,1,-1,.01,2000);
  camera.up.set(0,0,1);
  camera.position.set(18,-85,70);
  const controls=new OrbitControls(camera,canvas);
  controls.enablePan=false;
  controls.minZoom=.45;
  controls.maxZoom=6;
  controls.maxPolarAngle=Math.PI*.49;
  const render=()=>renderer.render(scene,camera);
  controls.addEventListener("change",render);
  const sky=new THREE.HemisphereLight(0xe0f5ff,0x51647b,1.65);
  sky.position.set(0,0,30);
  const sun=new THREE.DirectionalLight(0xfff4dc,2.6);
  sun.position.set(-45,-40,80);
  const rim=new THREE.DirectionalLight(0x8bdbff,1.35);
  rim.position.set(36,15,23);
  scene.add(sky,sun,rim);
  const group=new THREE.Group();
  scene.add(group);
  const clear=()=>{
    for (const part of group.children) {
      if (part instanceof THREE.Mesh || part instanceof THREE.LineSegments) {
        part.geometry.dispose();
        const materials=Array.isArray(part.material) ? part.material : [part.material];
        for (const m of materials) m.dispose();
      }
    }
    group.clear();
  };
  let span=44;
  function resize() {
    const w=canvas.clientWidth,h=canvas.clientHeight;
    if (!w || !h) return;
    const factor=span*.5/Math.min(w,h);
    camera.left=-w*factor;camera.right=w*factor;
    camera.top=h*factor;camera.bottom=-h*factor;
    camera.updateProjectionMatrix();
    renderer.setSize(w,h,false);
    render();
  }
  const observer=new ResizeObserver(resize);
  observer.observe(canvas);
  function update(model:ReviewModel,original?:ReviewModel) {
    clear();
    const vertices=new THREE.Float32BufferAttribute(model.points.flat(),3);
    const box=new THREE.Box3().setFromBufferAttribute(vertices);
    const centre=box.getCenter(new THREE.Vector3());
    const diagonal=box.getSize(new THREE.Vector3());
    span=1.1*diagonal.length();
    camera.position.setLength(Math.max(110,span));
    camera.far=Math.max(2000,span*3);
    group.position.copy(centre).multiplyScalar(-1);
    const grid=new THREE.GridHelper(80,40,0x417172,0x386268);
    grid.rotation.x=Math.PI/2;
    grid.position.z=-.05;
    grid.material.opacity=.34;
    grid.material.transparent=true;
    group.add(grid);
    const make=(points:THREE.BufferAttribute,indices:number[],colour:number,outline?:boolean)=>{
      const geo=new THREE.BufferGeometry();
      geo.setAttribute("position",points);
      geo.setIndex(indices);
      if (!outline) group.add(new THREE.Mesh(geo,new THREE.MeshStandardMaterial(
        {color:colour,side:THREE.DoubleSide,flatShading:true,roughness:.88})));
      const edges=new THREE.LineSegments(new THREE.EdgesGeometry(geo,7),
        new THREE.LineBasicMaterial({color:outline ? colour : 0x0a3943,depthTest:!outline,transparent:true,opacity:outline ? .79 : .56}));
      edges.renderOrder=outline ? 4 : 2;
      group.add(edges);
      if (outline) geo.dispose();
    };
    make(vertices,model.groups.roof,original ? 0x40d4b2 : 0x7ebfe4);
    make(vertices,model.groups.walls,0xe4ede8);
    make(vertices,model.groups.base,0x779c9e);
    if (original) make(new THREE.Float32BufferAttribute(original.points.flat(),3),original.groups.roof,0xa5dcff,true);
    resize();
  }
  function zoom(scale:number) {
    camera.zoom=THREE.MathUtils.clamp(camera.zoom*scale,controls.minZoom,controls.maxZoom);
    camera.updateProjectionMatrix();render();
  }
  function key(value:string) {
    if (value==="Home") controls.reset();
    else if (value==="+" || value==="=") zoom(1.2);
    else if (value==="-") zoom(1/1.2);
    else if (["ArrowLeft","ArrowRight","ArrowUp","ArrowDown"].includes(value)) {
      const spherical=new THREE.Spherical().setFromVector3(new THREE.Vector3(camera.position.x,camera.position.z,-camera.position.y));
      spherical.theta+=value==="ArrowRight" ? .18 : value==="ArrowLeft" ? -.18 : 0;
      spherical.phi=THREE.MathUtils.clamp(spherical.phi+(value==="ArrowUp" ? -.14 : value==="ArrowDown" ? .14 : 0),.03,controls.maxPolarAngle);
      const v=new THREE.Vector3().setFromSpherical(spherical);
      camera.position.set(v.x,-v.z,v.y);
      controls.update();
    } else return false;
    return true;
  }
  return {key,update,dispose(){
    observer.disconnect();controls.removeEventListener("change",render);controls.dispose();clear();renderer.dispose();
  }};
}

export default function ModelPanel({model,original}:{model:ReviewModel;original?:ReviewModel}) {
  const canvas=useRef<HTMLCanvasElement>(null);
  const view=useRef<ReturnType<typeof makeView>|null>(null);
  const [failed,setFailed]=useState(false);
  useEffect(()=>{
    const node=canvas.current!;
    const lost=()=>setFailed(true);
    node.addEventListener("webglcontextlost",lost);
    try {view.current=makeView(node);}
    catch {queueMicrotask(()=>setFailed(true));}
    return ()=>{node.removeEventListener("webglcontextlost",lost);view.current?.dispose();view.current=null;};
  },[]);
  useEffect(()=>{view.current?.update(model,original);},[model,original]);
  if (failed) return <p className="ps-placeholder">3D display unavailable. The model measurements are below.</p>;
  return <>
    <canvas ref={canvas} tabIndex={0}
      aria-label="3D roof. Drag or use arrow keys to orbit. Plus and minus zoom. Home resets."
      onKeyDown={e=>{if (view.current?.key(e.key)) e.preventDefault();}}/>
    <div className="ps-view-tools">
      <button aria-label="Zoom in 3D" onClick={()=>view.current?.key("+")}><Plus/></button>
      <button aria-label="Zoom out 3D" onClick={()=>view.current?.key("-")}><Minus/></button>
      <button aria-label="Reset 3D view" onClick={()=>view.current?.key("Home")}><RotateCcw/></button>
    </div>
  </>;
}
