// Every figure here is from the addr repo's own docs (December 2026 build) or the ABS 2021 Census pages for that suburb.
export const CH=[['','Overview'],['light','Sun and shade'],['rain','Rain and flood'],['heat','Heat and wind'],['ground','Ground'],['roof','House and roof'],['trees','Trees'],['street','Street edge'],['under','Pipes and services'],['rules','Planning rules'],['past','Photo history'],['value','Value'],['around','Around it'],['data','Sources and data']];
export const ANSWERS=[
 ['light','sun','Sun and shade','In July, 313 m² of the roof gets at least four hours of sun.','estimate','addr roof model'],
 ['rain','rain','Rain and flood','No flood overlay touches it. 700 m² of uphill ground drains here.','estimate','addr terrain model'],
 ['heat','heat','Heat and wind','Its block ran 7.8°C hotter than bushland in the 2018 study.','record','Cooling and Greening Melbourne'],
 ['ground','slope','Ground','It falls 3.9 m from the street to the back fence.','estimate','addr terrain model'],
 ['roof','box','House and roof','11 roof faces, 4.8 m at the peak, in terracotta.','checked','Shape and material reviewed'],
 ['trees','trees','Trees','11 crowns reach over the block and shade 27% of it.','estimate','addr tree scan'],
 ['street','street','Street edge','A 26.5 m nature strip. Half the district has 4.25 m or less.','estimate','Road reserve and photos'],
 ['under','services','Pipes and services','Yarra Valley Water’s area. The nearest mapped hydrant is 34.8 m away.','record','Vicmap'],
 ['rules','rules','Planning rules','General residential, with a design control over it.','record','Vicmap Planning'],
 ['past','images','Photo history','Two dated photos, but only 6.6% of the block is on both.','record','Dated aerial photos'],
 ['value','money','Value','Too few sales to compare, so addr gives no price.',null,null],
 ['around','map','Around it','81 parcels and 24 roads and paths within 120 m.','record','Vicmap'],
 ['data','data','Sources and data','Every figure can be downloaded with its source and date.',null,null]];
// Searches that read a local water, sewer or drain snapshot are left out. Those files stay on the computer that loaded them.
export const SEARCHES=[
 {id:'room',icon:'lot',q:'Room to build on Cambridge Road',v:1,t:262,on:'Cambridge Road',f:['Land 1,200 to 1,500 m²','Frontage 30 m or more','Depth 35 m or more','Slope 10% or less','Built on 20% or less','1,000 m² or more left over','With a neighbour, 3,000 m² or more','Zone GRZ1','Control DDO8'],r:[['27 Cambridge Road','With number 29 it passes 3,075 m²','1,342.7 m²']]},
 {id:'steep',icon:'slope',q:'Steep blocks with few trees',v:15,t:262,on:'Cambridge Road',f:['Slope 10% or more','Trees under 15%'],r:[]},
 {id:'hot',icon:'heat',q:'Bare blocks in the hottest spots',v:730,t:9917,f:['Block heat 8°C or more','Block trees under 15%','Lot trees under 10%'],r:[]},
 {id:'flood',icon:'waves',q:'A flood overlay on 1% or more of the block',v:824,t:9917,f:['Control SBO','Covers 1% or more'],r:[['50 Kipling Avenue','215.9 m² under the overlay, none of it on the house','873.3 m²'],['34 Kipling Avenue','299 m² of what’s left after setbacks is under it','1,004 m²']]},
 {id:'strip',icon:'street',q:'A nature strip 5 m wide or more',v:1103,t:5502,noun:'measured sites',f:['Strip 5 m or wider'],r:[['27 Cambridge Road','Wider than all but 36 measured sites','26.5 m']]},
 {id:'photos',icon:'images',q:'Seen clearly on two photo dates',v:71,t:9917,f:['Photo overlap 80% or more'],r:[['216–218 Hull Road','Dec 2023 and Nov 2025, 89% on both','3,087 m² shared']]},
 {id:'pond',icon:'waves',q:'Touches a mapped pond or wetland',v:6,t:9917,f:['Water areas','Touching the block'],r:[['121–123 Taylor Road','A wetland and a pond cover 40% of it','6,339 m²'],['267 Cambridge Road','Only the edge of Pembroke Wetland','An edge']]}];
export const SUB=[
 {name:'Mooroolbark',img:'21755',v:[23059,37,1994,400,2000,95.4,4.3,.2,31.8,46.2,20.4,19.3,48.6,21.4,4.0,2.1]},
 {name:'Croydon',img:'20682',v:[28608,39,1615,380,1985,83.4,11.4,5.0,31.9,37.9,26.4,30.0,42.9,27.1,4.3,1.7]},
 {name:'Kilsyth',img:'21354',v:[11699,38,1649,391,1972,84.7,14.1,1.3,32.5,43.4,19.8,27.8,42.1,19.5,3.6,1.9]},
 {name:'Lilydale',img:null,v:[17348,40,1764,369,1950,79.7,18.9,.1,33.1,44.5,19.0,25.0,45.0,18.9,3.4,2.0]}];
export const MEAS=[['People','n'],['Middle age','y'],['Household income a week','$'],['Rent a week','$'],['Mortgage a month','$'],['Separate houses','%'],['Townhouses and terraces','%'],['Flats','%'],['Owned outright','%'],['With a mortgage','%'],['Rented','%'],['People living alone','%'],['Couples with children','%'],['Bachelor degree or higher','%'],['Out of work','%'],['Cars per home','n']];
export const AGES=[6.7,6.7,6.4,5.9,6.3,6.7,7.9,8.0,6.5,6.5,6.1,5.5,5.4,4.7,4.3,3.2,1.7,1.5];
export const PLACES=[['21755','Mooroolbark','Victoria'],['10463','Bondi Beach','New South Wales'],['70005','Alice Springs','Northern Territory'],['60276','Hobart','Tasmania'],['20766','Docklands','Victoria'],['30379','Brisbane City','Queensland'],['51230','Perth','Western Australia'],['40002','Adelaide','South Australia']];
export const STATES=[['NSW','New South Wales',4542],['VIC','Victoria',2944],['QLD','Queensland',3233],['WA','Western Australia',1699],['SA','South Australia',1696],['TAS','Tasmania',776],['NT','Northern Territory',303],['ACT','Australian Capital Territory',136]];
export const WALL=['10906','22315','20774','14024','22086','21165','22627','13297','22176','40002','22757','20766','22174','80038','21706','10166','22628','30379','21640','22685'];
export const WALLN={10906:'Chippendale',22315:'Southbank',20774:'Donvale',14024:'Ultimo',22086:'Point Cook',21165:'Heathmont',22627:'Vermont',13297:'Pyrmont',22176:'Ringwood North',40002:'Adelaide',22757:'West Melbourne',20766:'Docklands',22174:'Ringwood',80038:'Canberra City',21706:'Mitcham',10166:'Balmain East',22628:'Vermont South',30379:'Brisbane City',21640:'Melbourne',22685:'Wantirna'};
