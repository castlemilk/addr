import { cycle, shift, weeklyUrl } from "./week";

// A local calendar import. No account, place, conditional feed URL or
// browser identity belongs in an event synced to someone else's calendar.
export function reminder(origin:string,today:string,weekday:number,now:Date) {
  const link=new URL(weeklyUrl,origin).href;
  const first=shift(cycle(today,weekday),7).replaceAll("-","");
  const stamp=now.toISOString().replace(/\.\d{3}/,"").replaceAll("-","").replaceAll(":","");
  const day=["SU","MO","TU","WE","TH","FR","SA"][weekday];
  return [
    "BEGIN:VCALENDAR","VERSION:2.0","PRODID:-//addr//Weekly digest//EN","CALSCALE:GREGORIAN",
    "BEGIN:VEVENT","UID:weekly-digest@"+new URL(origin).hostname,"DTSTAMP:"+stamp,
    "DTSTART:"+first+"T090000","DURATION:PT10M","RRULE:FREQ=WEEKLY;BYDAY="+day,
    "SUMMARY:Read your local brief","CLASS:PRIVATE","TRANSP:TRANSPARENT","URL:"+link,
    "DESCRIPTION:Open addr in your usual browser.\\n"+link,
    "BEGIN:VALARM","ACTION:DISPLAY","TRIGGER:PT0M","DESCRIPTION:Read your local brief",
    "END:VALARM","END:VEVENT","END:VCALENDAR","",
  // Calendar lines here are ASCII, including the URL's encoded hostname.
  ].map(line=>line.replace(/(.{73})(?=.)/g,"$1\r\n ")).join("\r\n");
}
