/** The addr mark: a roof from above at half past three on a January afternoon. */
export function AddrMark({ size=32 }:{ size?:number }) {
  return <svg viewBox="6 7 33 28" width={size*33/28} height={size} aria-hidden focusable="false">
    <path fill="currentColor" d="M8 9H28L36.7 12.7V32.7H16.7L8 29Z"/>
    <path fill="#ffe682" d="M8 9H28L18 19Z"/><path fill="#ffd21f" d="M28 9V29L18 19Z"/>
    <path fill="#f2a900" d="M28 29H8L18 19Z"/><path fill="#ffc400" d="M8 29V9L18 19Z"/>
  </svg>;
}
