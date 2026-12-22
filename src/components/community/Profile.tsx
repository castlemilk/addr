"use client";

import { useState } from "react";
import { Check, Dices, LogOut } from "lucide-react";
import { accessories, animals, skies, type AvatarStyle, type Member } from "@/lib/community/model";
import { ErrorLine, Modal, useAction, useSession } from "./client";
import Avatar, { colours } from "./Avatar";

function randomLook():AvatarStyle {
  const [a,b,c]=crypto.getRandomValues(new Uint32Array(3));
  return {animal:a%animals.length,sky:b%skies.length,accessory:c%accessories.length};
}

function Wardrobe({member,choose}:{member:Member;choose:(v:AvatarStyle)=>void}) {
  const {avatar}=member;
  return <div className="co-picker">
    <div className="co-preview">
      <Avatar member={member} size={96}/>
      <div><strong>{member.name ? "@"+member.name : "Your avatar"}</strong>
        <p>{animals[avatar.animal]} on {skies[avatar.sky].toLowerCase()}</p>
        <button className="su-text" type="button" onClick={()=>choose(randomLook())}><Dices size={16}/>Shuffle</button>
      </div>
    </div>
    <fieldset><legend>Animal</legend><div className="co-options">
      {animals.map((name,animal)=><button type="button" key={name} aria-label={name} title={name}
        aria-pressed={avatar.animal===animal} onClick={()=>choose({...avatar,animal})}>
        <Avatar member={{...member,avatar:{animal,sky:avatar.sky,accessory:0}}} size={40}/>
      </button>)}
    </div></fieldset>
    <fieldset><legend>Background</legend><div className="co-options co-swatches">
      {skies.map((name,sky)=><button type="button" key={name} aria-label={name} title={name}
        aria-pressed={avatar.sky===sky} onClick={()=>choose({...avatar,sky})}>
        <span style={{background:colours[sky][0],color:sky===7 ? "white" : undefined}}>
          {avatar.sky===sky && <Check size={16} strokeWidth={3}/>}</span>
      </button>)}
    </div></fieldset>
    <fieldset><legend>Accessory</legend><div className="co-wear">
      {accessories.map((name,accessory)=><button type="button" key={name} aria-pressed={avatar.accessory===accessory}
        onClick={()=>choose({...avatar,accessory})}>{name}</button>)}
    </div></fieldset>
  </div>;
}

type Mode="join"|"login"|"edit";
export default function Profile({mode,close,done,signedOut}:{mode:Mode;close:()=>void;done:(name:string)=>void;signedOut:()=>void}) {
  const {page:{me},announce}=useSession();
  const [view,setView]=useState(mode);
  const [name,setName]=useState(me?.name??"");
  const [avatar,choose]=useState<AvatarStyle>(()=>me?.avatar??randomLook());
  const {pending,run,error,clear}=useAction();
  const editing=view==="edit";
  const joining=view==="join";
  const title=editing ? "Your profile" : joining ? "Join the community" : "Sign in";
  return <Modal title={title} close={close} busy={pending}>
    <form className="co-form" onSubmit={e=>{
      e.preventDefault();
      const password=String(new FormData(e.currentTarget).get("password")??"");
      run(editing ? {action:"avatar",avatar} : joining ? {action:"join",name,password,avatar} : {action:"login",name,password},
        (_,signed)=>{
          const handle=signed??me?.name??name;
          announce(editing ? "Avatar updated" : "Signed in as @"+handle);
          done(handle);
        });
    }}>
      {!editing && <>
        <div className="co-account-switch">
          {joining ? "Already have a profile?" : "New to the community?"}
          <button className="su-text" type="button" disabled={pending} onClick={()=>{setView(joining?"login":"join");clear();}}>
            {joining ? "Sign in" : "Create a profile"}
          </button>
        </div>
        <div className="co-credentials">
          <label>Username<input data-first name="username" autoComplete="username" autoCapitalize="none" spellCheck={false}
            required minLength={3} maxLength={24} pattern="[A-Za-z0-9_]{3,24}" title="3–24 letters, numbers or underscores"
            value={name} onChange={e=>setName(e.target.value)} placeholder="e.g. RiverGum"/></label>
          <label>Password<input key={view} name="password" type="password" required minLength={12} maxLength={128}
            autoComplete={joining?"new-password":"current-password"} placeholder={joining?"12 or more characters":"Password"}/></label>
        </div>
        {joining && <p className="co-fine">Your username is public. Use a nickname and keep your password safe. There’s no email reset.</p>}
      </>}
      {view!=="login" && <Wardrobe member={{name,avatar}} choose={choose}/>}
      <ErrorLine text={error}/>
      <div className="co-form-end">
        {editing && <button type="button" className="su-text" disabled={pending} onClick={()=>run({action:"logout"},signedOut)}>
          <LogOut size={16}/>Sign out</button>}
        <button className="su-button su-primary" disabled={pending}>{pending ? "Please wait…" : editing ? "Save avatar" : joining ? "Create profile" : "Sign in"}</button>
      </div>
    </form>
  </Modal>;
}
