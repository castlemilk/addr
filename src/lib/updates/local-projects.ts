import type { Prompt } from "../community/model";
import type { Entry } from "./model";

// Keep each suggested question beside the exact public record it refers to.
// Only the notice goes into the archive. Editing a draft must never create
// a new edition of a council notice or notify anyone.
const selections=[
  {
    source: {
      id: "maroondah-works",
      name: "Maroondah City Council",
      url: "https://www.maroondah.vic.gov.au/Development/Developing-Maroondah/Maroondah-projects",
      category: "works",
      places: ["LGA:24410"]
    },
    items: [
      {
        notice: {
          title: "Shared path on Greenwood Avenue in Ringwood",
          summary: "The new path for walking and cycling will run from Bedford Road to Reilly Street, away from the roadway. Council scheduled work from November 2026 to the end of February 2027. Weather and utility work may affect the timing.",
          url: "https://www.maroondah.vic.gov.au/Development/Developing-Maroondah/Maroondah-projects/Greenwood-Avenue-streetscape-enhancements",
          places: ["22174:GREENWOOD AVENUE"],
          reviewedOn: "2026-12-22"
        },
        question: {
          topic: "Transport",
          title: "Where would you join the shared path on Greenwood Avenue?",
          body: "Coming from Ringwood station or Jubilee Park, which crossing would you use to reach the path? What would make that connection easier on foot or by bike?"
        }
      },
      {
        notice: {
          title: "Glenvale Road reconstruction planned in Ringwood North",
          summary: "Council is designing the reconstruction of the Ringwood North section of Glenvale Road. It expects construction to start in late 2027.",
          url: "https://www.maroondah.vic.gov.au/Development/Developing-Maroondah/Maroondah-projects/Glenvale-Road-reconstruction-and-upgrade",
          places: ["22176:GLENVALE ROAD"],
          reviewedOn: "2026-12-22"
        },
        question: {
          topic: "Transport",
          title: "Which part of Glenvale Road is hardest to cross on foot?",
          body: "For the Ringwood North stretch, is there a junction where a crossing, kerb ramp or better sightline would help? Please use street names and leave out house numbers."
        }
      },
      {
        notice: {
          title: "Main Street works in Croydon",
          summary: "Work began in September 2026. Council scheduled a break from 22 December, with crews due back on 11 January 2027. Check the project map for access to shops during each stage.",
          url: "https://yoursay.maroondah.vic.gov.au/croydon-main-street-revitalisation",
          places: ["20682"],
          reviewedOn: "2026-12-22"
        },
        question: {
          topic: "Local services",
          title: "How are you getting to the shops on Main Street in Croydon?",
          body: "Which route from the station or car park has worked for you during construction? Include the week you visited so others can tell which stage you saw."
        }
      },
      {
        notice: {
          title: "New footpath proposed for Milton Street and Pleasant Drive",
          summary: "Maroondah plans to connect the two streets to improve the walk to Heathmont shops, schools and public transport. Council gave late 2026 as an approximate start.",
          url: "https://www.maroondah.vic.gov.au/Development/Developing-Maroondah/Maroondah-projects/Milton-Street-and-Pleasant-Drive-footpath-works",
          places: ["21165"],
          reviewedOn: "2026-12-22"
        },
        question: {
          topic: "Transport",
          title: "Where would a footpath make the biggest difference on the walk into Heathmont?",
          body: "If you walk along Milton Street or Pleasant Drive, where do you have to change sides or leave the path? What would improve that part of the trip?"
        }
      }
    ]
  },
  {
    source: {
      id: "manningham-works",
      name: "Manningham Council",
      url: "https://yoursay.manningham.vic.gov.au/",
      category: "works",
      places: ["LGA:24210"]
    },
    items: [
      {
        notice: {
          title: "Playground renewal at Daniel Reserve in Donvale",
          summary: "Feedback on the concept design closed on 11 December 2026. Council will use the responses to refine its plans for the playground as part of the 2026–27 open space program.",
          url: "https://yoursay.manningham.vic.gov.au/daniel-reserve-playspace-upgrade",
          places: ["20774"],
          updatedOn: "2026-12-11",
          reviewedOn: "2026-12-22"
        },
        question: {
          topic: "Local services",
          title: "What would make Daniel Reserve easier to use with a pram?",
          body: "Think about getting from the entrance to the play equipment. Is there a gate, a stretch of path or a lack of shade that makes the trip difficult?"
        }
      }
    ]
  },
  {
    source: {
      id: "whitehorse-works",
      name: "Whitehorse City Council",
      url: "https://www.whitehorse.vic.gov.au/news-and-media",
      category: "works",
      places: ["LGA:26980"]
    },
    items: [
      {
        notice: {
          title: "Funding for the Terrara Park play space in Vermont South",
          summary: "The play space received a $250,000 grant for improvements through Pick My Park. The funding announcement gives no construction date.",
          url: "https://www.whitehorse.vic.gov.au/news-and-media/our-parks-were-picked",
          places: ["22628"],
          publishedOn: "2026-12-08",
          reviewedOn: "2026-12-22"
        },
        question: {
          topic: "Local services",
          title: "What would keep you at Terrara Park for another half hour?",
          body: "Would shade, seating near the play space or a more accessible path help most? Which part of the park do you have in mind?"
        }
      }
    ]
  },
  {
    source: {
      id: "school-projects-vic",
      name: "Victorian School Building Authority",
      url: "https://www.schoolbuildings.vic.gov.au/",
      category: "works",
      places: ["VIC"]
    },
    items: [
      {
        notice: {
          title: "New learning building for Vermont Primary School",
          summary: "The project includes learning spaces for science, technology, engineering, the arts and maths, as well as school offices. The authority estimates completion in the last quarter of 2028.",
          url: "https://www.schoolbuildings.vic.gov.au/vermont-primary-school",
          places: ["22627"],
          updatedOn: "2026-05-05",
          reviewedOn: "2026-12-22"
        },
        question: {
          topic: "Transport",
          title: "Which crossings near Vermont Primary School need a closer look?",
          body: "During construction, which public footpath or crossing would you most want kept clear? Please describe the streets and leave out names, school routines and personal details."
        }
      }
    ]
  },
  {
    source: {
      id: "knox-planning",
      name: "Knox City Council",
      url: "https://www.knox.vic.gov.au/",
      category: "planning",
      places: ["LGA:23670"]
    },
    items: [
      {
        notice: {
          title: "Planning scheme review covers Wantirna Health Precinct West",
          summary: "The August 2023 plan for the Boronia Road precinct includes housing, health and education facilities, a public plaza and a wetland. The planning amendment was gazetted on 30 August 2024. See pages 24 and 99 of the October 2026 council agenda (PDF).",
          reference: "C185knox",
          url: "https://www.knox.vic.gov.au/sites/default/files/2026-10/2026-10-26-AgendaMeetingofCouncil.pdf#page=24",
          places: ["22685"],
          issuedOn: "2026-10-26",
          reviewedOn: "2026-12-22"
        },
        question: {
          topic: "Planning",
          title: "How would you get to the proposed plaza on Boronia Road?",
          body: "Looking at the Wantirna precinct plan, where would you want a walking route or a connection to a bus stop? Which part of the trip would still be difficult?"
        }
      }
    ]
  },
  {
    source: {
      id: "melbourne-works",
      name: "City of Melbourne",
      url: "https://participate.melbourne.vic.gov.au/",
      category: "works",
      places: ["LGA:24600"]
    },
    items: [
      {
        notice: {
          title: "Hawke Street greening in West Melbourne",
          summary: "The design endorsed in May 2026 aims to reduce through traffic and improve connections for walking and cycling. The City of Melbourne expects work to start in early 2027.",
          url: "https://participate.melbourne.vic.gov.au/hawke-street-greening",
          places: ["22757"],
          reviewedOn: "2026-12-22"
        },
        question: {
          topic: "Environment",
          title: "Where along Hawke Street would more shade help most?",
          body: "If you walk or ride through West Melbourne, which stretch gets uncomfortable in summer? What would make it easier to use without blocking a crossing?"
        }
      }
    ]
  },
  {
    source: {
      id: "sydney-works",
      name: "City of Sydney",
      url: "https://www.cityofsydney.nsw.gov.au/",
      category: "works",
      places: ["LGA:17200"]
    },
    items: [
      {
        notice: {
          title: "Bay Street depot renewal in Ultimo",
          summary: "The city expects to finish interim work on the western side of the depot in 2027. It plans to lodge an application for a new building in 2027 and start the main upgrades in 2028.",
          url: "https://www.cityofsydney.nsw.gov.au/building-facility-upgrades/renewing-bay-street-depot-ultimo",
          places: ["14024:BAY STREET"],
          reviewedOn: "2026-12-22"
        },
        question: {
          topic: "Transport",
          title: "What needs to stay accessible near the Bay Street depot?",
          body: "Which walking or cycling connection in Ultimo do you rely on? What would help you use it while the depot is being upgraded?"
        }
      },
      {
        notice: {
          title: "Proposed changes to late-night trading areas in Chippendale",
          summary: "The proposal covers Knox and Grafton streets near Broadway and part of Meagher Street. Public comment closed on 4 December 2026. Check the city’s proposal for the exact boundaries.",
          url: "https://www.cityofsydney.nsw.gov.au/policy-planning-changes/your-say-planned-special-entertainment-precincts",
          category: "planning",
          stage: "proposal",
          places: ["10906"],
          reviewedOn: "2026-12-22"
        },
        question: {
          topic: "Planning",
          title: "What would help late-night venues and neighbours share Meagher Street?",
          body: "The city’s feedback period has closed. From your experience of the area, where would lighting, a quieter way home or a better place for pickups help?"
        }
      }
    ]
  },
  {
    source: {
      id: "nsw-transport-projects",
      name: "NSW Government",
      url: "https://www.nsw.gov.au/ministerial-releases",
      category: "transport",
      places: ["NSW"]
    },
    items: [
      {
        notice: {
          title: "Route 444 between Balmain East Wharf and Leichhardt",
          summary: "Transport for NSW scheduled the new service between the wharf and Leichhardt Marketplace from 16 November 2026. Check the timetable before travelling.",
          url: "https://www.nsw.gov.au/ministerial-releases/new-bus-route-from-balmain-east-to-leichhardt",
          places: ["10166"],
          publishedOn: "2026-10-23",
          effectiveOn: "2026-11-16",
          reviewedOn: "2026-12-22"
        },
        question: {
          topic: "Transport",
          title: "How does the 444 fit with ferries at Balmain East Wharf?",
          body: "If you have tried the connection, which direction did you travel and roughly how long did you wait? Please check the current timetable before planning a trip."
        }
      },
      {
        notice: {
          title: "Contract awarded for Pyrmont metro station",
          summary: "The station site is between Union Street and Pyrmont Bridge Road. Sydney Metro expects major station construction to begin in mid-2027 and is targeting a 2032 opening.",
          url: "https://www.nsw.gov.au/ministerial-releases/pyrmont-metro-contract-awarded",
          places: ["13297"],
          publishedOn: "2026-12-04",
          reviewedOn: "2026-12-22"
        },
        question: {
          topic: "Transport",
          title: "Which entrance would you use at Pyrmont metro station?",
          body: "The plan shows entrances on opposite sides of the site. Which route would you take from your bus stop or the waterfront, and where would a safer crossing help?"
        }
      }
    ]
  }
] as const;

export const projectSources=selections.map(({source,items})=>({
  source,items:items.map(({notice})=>notice),
}));

export function projectQuestion(record:Entry):Omit<Prompt,"sources">|undefined {
  if (!record.reviewedOn || record.scopes.length!==1 || record.match==="permit") return;
  const publisher=selections.find(p=>p.source.id===record.source);
  return publisher?.items.find(({notice:item})=>item.url===record.url && item.places[0]===record.scopes[0].key &&
    item.reviewedOn===record.reviewedOn && item.title===record.title && item.summary===record.summary)?.question;
}
