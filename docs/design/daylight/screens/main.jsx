// Opens the screens in a page. Links that a design leaves open go to the nearest drawn screen.
import {createRoot} from 'react-dom/client';
import {App} from './app.jsx';
import {go} from './shared.jsx';
const NAMES={'Roof lines':'bench/roof','The whole scan':'bench/flow','Mooroolbark':'suburb','Homes for sale':'homes','Banksia Rise':'street','Cambridge Road':'report','Map':'map','Local brief':'brief','Australia':'suburbs','Victoria':'suburbs','27':'report','12':'home/a','12 Banksia Rise':'home/a','Review queues':'bench','Data quality':'bench/quality','Site visits':'bench/visits','Everything else':'everything','Outlines':'bench/scene','Scanning':'bench/run','Teaching':'bench/train','Photo dates':'bench/dates','Records':'bench/records','Team':'bench/team','Community':'street','Sample suburb':'suburb','Sample street':'map','Try a change':'extend','Is the creek path safe after rain?':'thread','Thinking of walking the kids that way':'thread','Sign in':'me'};
document.addEventListener('click',e=>{const a=e.target.closest('a[href="#"],a[href="#saved"]');if(!a)return;e.preventDefault();if(a.classList.contains('ad-home'))return go('front');if(a.getAttribute('href')==='#saved')return go('saved');const t=NAMES[a.textContent.trim()]||(a.closest('.ad-post')?'thread':null);if(t)go(t)});
document.addEventListener('click',e=>{const b=e.target.closest('.ad-head button');if(b&&/^Sign in/.test(b.textContent.trim()))go('me')});
createRoot(document.getElementById('app')).render(<App/>);
