import styles from "./views.module.css";

/** A short row of choices where one is always on. */
export default function Pick<T extends string>({label,options,value,choose}:{
  label:string;options:readonly (readonly [T,string])[];value:T;choose:(value:T)=>void;
}) {
  return <div className={styles.pick} role="group" aria-label={label}>{options.map(([key,name])=>
    <button key={key} type="button" aria-pressed={key===value} onClick={()=>choose(key)}>{name}</button>)}</div>;
}
