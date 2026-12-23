// Homes, prices, street names, people and notes are samples. Block shapes, the roof of 27 Cambridge Road,
// suburb figures and council notices come from the addr repo.
export const HOMES=[
 {id:'a',geo:'heat',turn:200,street:'12 Banksia Rise',price:'$895,000',guide:'$860,000 to $940,000',beds:3,baths:2,cars:2,img:['a-front','a-living','a-yard'],kind:'Brick house, renovated',open:'Sat 11 am',openH:11,why:'Deep shade over the back yard from six trees.',lot:870,roof:138,trees:6,slope:4,type:'House'},
 {id:'b',geo:'wind',turn:-24,street:'41 Ironbark Way',price:'$1,040,000',guide:'$990,000 to $1,080,000',beds:4,baths:2,cars:2,img:['b-front','a-living','a-yard'],kind:'Split-level on a slope',open:'Sat 1:30 pm',openH:13.5,why:'The biggest block here, open to the north-west wind.',lot:1372,roof:331,trees:7,slope:14,type:'House'},
 {id:'c',geo:'flood',turn:20,street:'3 Lorikeet Court',price:'$780,000',guide:'$740,000 to $800,000',beds:3,baths:2,cars:2,img:['c-front','a-living','a-yard'],kind:'Low-set home by the creek reserve',open:'Sun 10 am',openH:10,why:'35% of the block sits under a flood planning control.',lot:864,roof:286,trees:0,slope:2,over:35,type:'House'}];
export const NOTES=[
 {h:7,p:[-46,14],who:'Lives on the street, 11 years',k:'Parking',t:'The station car park is full by 7:15 on weekdays. Side streets still have room.'},
 {h:8.5,p:[30,-20],who:'Parent, two doors down',k:'Kids',t:'Kids walk to school in a group from the corner. New families join in all the time.'},
 {h:12,p:[8,16],who:'Lives over the back fence',k:'Gardens',t:'The big gums drop bark in summer. Clean the gutters before Christmas.'},
 {h:15.5,p:[-20,-22],who:'Lives on the street, 4 years',k:'Noise',t:'Twenty busy minutes at school pick-up, then it goes quiet again.'},
 {h:18,p:[48,10],who:'Lives on the street, 11 years',k:'Neighbours',t:'Street cricket most warm evenings. Someone always brings a bat.'},
 {h:20.5,p:[-4,-30],who:'Shift worker, corner house',k:'After dark',t:'Dark at the bend. A second street light has been asked for.'}];
export const POSTS=[
 {id:1,member:{name:'galah-gate',avatar:{animal:1,sky:4,accessory:0}},place:'Banksia Rise',when:'3 hours ago',topic:'Planning',title:'Has anyone read the notice about the corner block?',body:'It went up on the fence on Monday. It says six townhouses, and comments close on 24 January.',sources:['Planning notice (sample)','Photo of the sign (sample)'],score:14,replies:9,hour:8.5},
 {id:2,member:{name:'wombat-lane',avatar:{animal:2,sky:0,accessory:3},persona:'leon'},place:'Banksia Rise',when:'yesterday',topic:'Transport',title:'How long is the walk to the station with a pram?',body:'The map says nine minutes. I would like to know about the kerbs and the hill by the reserve.',score:8,replies:5,hour:7.5},
 {id:3,member:{name:'blue-wren',avatar:{animal:3,sky:2,accessory:1}},place:'Banksia Rise',when:'Sunday',topic:'Environment',title:'Two of the street gums have white tags on them',body:'Does a tag mean they are being checked, or taken out? One of them shades three front yards.',sources:['Council tree page (sample)'],score:21,replies:12,hour:15},
 {id:4,member:{name:'possum-nine',avatar:{animal:7,sky:6,accessory:0}},place:'Banksia Rise',when:'last week',topic:'Question',title:'Which side of the street stays cooler in January?',body:'We are looking at two homes across from each other and the photos do not say.',score:6,replies:4,hour:17}];
export const NOTICES=[
 {t:'Cambridge Road pavement repairs between Durham Road and Swansea Road',b:'The stretch from Montrose Road to Swansea Road is planned for December 2026 to February 2027.',k:'Roads',where:'Cambridge Road',when:'Dec to Feb'},
 {t:'Mooroolbark Place Plan moves towards a public draft',b:'Council held workshops in October 2026. Feedback on the draft is listed for early 2027.',k:'Have your say',where:'All of Mooroolbark',when:'Early 2027'},
 {t:'Funding for McDermott Avenue Reserve and a Kilsyth bike space',b:'The old netball courts will be prepared for public use. Council plans to start in the 2027–28 financial year.',k:'Parks',where:'McDermott Avenue',when:'2027–28'}];
