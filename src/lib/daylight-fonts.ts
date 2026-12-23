import { Funnel_Display, Funnel_Sans } from "next/font/google";

const display=Funnel_Display({ subsets:["latin"],variable:"--font-funnel-display" });
const text=Funnel_Sans({ subsets:["latin"],variable:"--font-funnel-sans" });

// Put these on the root of each public page. The workbench keeps Geist.
export const daylightFonts=display.variable+" "+text.variable;
