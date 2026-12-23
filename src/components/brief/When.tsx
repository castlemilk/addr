import styles from "./when.module.css";

const calendar=new Intl.DateTimeFormat("en-AU",{day:"numeric",month:"short",year:"numeric",timeZone:"Australia/Sydney"});

/** The date a story turns on. Sun marks one that the reader can still act before. */
export default function When({day,label,act=false}:{day:string|number;label:string;act?:boolean}) {
  const parts=Object.fromEntries(calendar.formatToParts(new Date(day)).map(({type,value})=>[type,value]));
  return <p className={styles.when} data-act={act}><small>{label} </small><b>{parts.day} {parts.month}</b><small> {parts.year}</small></p>;
}
