// Original AP Environmental Science study material, organized by the 2026–27 CED.
export const environmentalUnits=[
 ['The Living World: Ecosystems','Biomes|Biogeochemical cycles|Energy flow'],
 ['The Living World: Biodiversity','Biodiversity|Ecosystem services|Succession'],
 ['Populations','Population growth|Carrying capacity|Demography'],
 ['Earth Systems and Resources','Plate tectonics|Soils|Atmosphere and climate'],
 ['Land and Water Use','Agriculture|Forestry and fisheries|Water use'],
 ['Energy Resources and Consumption','Energy sources|Electricity|Efficiency'],
 ['Atmospheric Pollution','Primary and secondary pollutants|Smog|Acid deposition'],
 ['Aquatic and Terrestrial Pollution','Water pollution|Solid waste|Toxic substances'],
 ['Global Change','Climate change|Ocean acidification|Biodiversity loss']
];
export const environmentalGuides=[
 'Energy enters most ecosystems through photosynthesis and moves through trophic levels, with much lost as heat at each transfer. Matter cycles among organisms, water, land, and air. Distinguish carbon, nitrogen, phosphorus, and hydrologic pathways when explaining a disturbance.',
 'Biodiversity includes genetic, species, and ecosystem variety. It can support resilience and services such as pollination and water purification. Disturbance and succession change communities over time; the outcome depends on prior conditions, dispersal, and human action.',
 'Population size changes through births, deaths, immigration, and emigration. Exponential growth assumes no limiting resources; logistic growth slows near carrying capacity. Age structure and survivorship help explain a population’s trajectory.',
 'Tectonic activity shapes landforms and hazards. Soil forms through weathering and biological processes and can be depleted faster than it develops. Atmospheric circulation and unequal heating shape climate patterns; distinguish weather from climate.',
 'Land-use choices trade short-term production against soil, habitat, and water impacts. Compare irrigation, fertilizers, pesticides, forestry, and fisheries by their mechanisms and limits. Sustainability claims should name the resource and timescale.',
 'Energy sources differ in renewability, emissions, land use, reliability, and waste. Compare energy inputs and useful outputs in consistent units. Efficiency gains reduce required inputs for a service, but demand patterns also matter.',
 'Primary pollutants are emitted directly; secondary pollutants form in the atmosphere. Ground-level ozone forms through photochemical reactions involving nitrogen oxides and volatile organic compounds. Explain how exposure, transport, and controls affect health.',
 'Water quality depends on pollutants, temperature, oxygen, and ecosystem context. Nutrient runoff can trigger blooms and low dissolved oxygen. Waste prevention, treatment, and safe disposal target different steps in a pollution pathway.',
 'Greenhouse gases alter Earth’s energy balance; climate change affects temperature, water, ecosystems, and people. Dissolved carbon dioxide can lower ocean pH. Evaluate mitigation and adaptation separately and identify the evidence and uncertainty in a claim.'
];
export const environmentalCards=[
 `Why does energy decrease at higher trophic levels?|Organisms use much energy for metabolism and release heat, leaving less biomass energy for the next level.
Which cycle has no major atmospheric gas phase?|The phosphorus cycle.
What process fixes atmospheric carbon into organic molecules?|Photosynthesis.
What is a terrestrial biome?|A broad land ecosystem characterized by climate and characteristic vegetation.`,
 `What are ecosystem services?|Benefits people obtain from ecosystems, such as pollination, water purification, and flood regulation.
What is primary succession?|Community development on a surface without preexisting soil.
How does genetic diversity help a population?|Variation may improve its ability to respond to changing conditions.
What can reduce species richness on an island?|Small area and isolation can increase extinction risk and limit immigration.`,
 `What changes a population’s size?|Births and immigration add individuals; deaths and emigration remove them.
What is carrying capacity?|The approximate population size an environment can sustain under given conditions.
What does an age-structure diagram show?|The distribution of individuals across age groups and sexes.
When is exponential growth a poor long-term model?|When resource limits and density-dependent effects become important.`,
 `What drives plate movement?|Processes associated with heat transfer within Earth’s interior.
Why is topsoil vulnerable?|It can erode much faster than it forms through weathering and biological processes.
What does the troposphere contain?|Most atmospheric mass and nearly all weather.
How do weather and climate differ?|Weather describes short-term conditions; climate describes long-term patterns.`,
 `What is eutrophication?|Excess nutrients stimulate algal growth, often followed by oxygen depletion.
How can drip irrigation conserve water?|It delivers water near plant roots with less evaporation and runoff than some other methods.
What is an externality of pesticide use?|A cost such as harm to non-target organisms that may not appear in the market price.
What does maximum sustainable yield attempt to estimate?|A harvest rate that a population could replace under modeled conditions.`,
 `What is energy efficiency?|Useful output divided by energy input for a defined service or process.
Why are solar and wind called intermittent?|Their output varies with sunlight and wind conditions.
What is a life-cycle comparison?|An assessment that includes impacts from extraction through operation and disposal.
What does a kilowatt-hour measure?|Energy, equal to using one kilowatt of power for one hour.`,
 `What is a primary air pollutant?|A pollutant emitted directly from a source.
What is ground-level ozone?|A secondary pollutant formed through sunlight-driven reactions involving NOx and volatile organic compounds.
Why can an inversion worsen pollution?|A warm layer above cooler air limits vertical mixing and traps pollutants near the ground.
What can acid deposition damage?|Aquatic ecosystems, soils, vegetation, and built materials.`,
 `Why can nutrient runoff lower dissolved oxygen?|Algal blooms die and decomposers consume oxygen as they break down biomass.
What is bioaccumulation?|A contaminant builds up within an organism over time.
How does biomagnification differ?|Contaminant concentrations increase at higher trophic levels.
What is point-source pollution?|Pollution traceable to a specific discharge location.`,
 `How do greenhouse gases warm Earth?|They absorb and re-emit outgoing infrared radiation, changing the planet’s energy balance.
What causes ocean acidification?|Ocean water absorbs CO₂, shifting carbonate chemistry and lowering pH.
How do mitigation and adaptation differ?|Mitigation reduces causes of climate change; adaptation reduces harm from its effects.
Why can habitat fragmentation threaten species?|It divides populations, limits movement, and increases edge effects.`
];
const n=(r,a,b)=>a+Math.floor(r()*(b-a+1));
const item=(id,unit,topic,name,build)=>({id:`apes-${id}`,version:1,courseId:'apes',unit,topic,skill:'Mathematical Routines',name,review:'draft',build});
const q=(prompt,value,explanation)=>({prompt,answer:{type:'number',value,relativeTolerance:1e-6},input:{type:'number',hint:'Enter the numerical result.'},explanation});
export const environmentalTemplates=[
 item('trophic-energy',1,'1.3','Trophic energy transfer',r=>{const energy=n(r,2,9)*1000,rate=n(r,5,15)/100;return q(`A producer level contains ${energy} kJ of energy. If ${(rate*100).toFixed(0)}% reaches primary consumers, how many kJ reach them?`,energy*rate,`Multiply the producer energy by the transfer fraction: ${energy} × ${rate} = ${energy*rate} kJ.`);}),
 item('percent-change',2,'2.1','Biodiversity percent change',r=>{const before=n(r,20,80),lost=n(r,2,10);return q(`A survey finds ${before} species before a disturbance and ${before-lost} afterward. What percent of the original species count was lost?`,100*lost/before,`Loss/original × 100 = ${lost}/${before} × 100 ≈ ${(100*lost/before).toFixed(2)}%. The count alone does not measure genetic diversity.`);}),
 item('population-growth',3,'3.1','Population change',r=>{const births=n(r,10,30),deaths=n(r,5,15),immigration=n(r,1,10),emigration=n(r,1,10);return q(`A population records ${births} births, ${deaths} deaths, ${immigration} immigrants, and ${emigration} emigrants. Find the net change.`,births-deaths+immigration-emigration,`Net change = births − deaths + immigration − emigration = ${births} − ${deaths} + ${immigration} − ${emigration} = ${births-deaths+immigration-emigration}.`);}),
 item('soil-volume',4,'4.2','Soil erosion rate',r=>{const area=n(r,2,8),depth=n(r,1,5);return q(`A field loses ${depth} mm of topsoil across ${area} km². Find the volume lost in cubic meters.`,depth*area*1000,`Convert ${depth} mm to ${depth/1000} m and ${area} km² to ${area*1e6} m², then multiply: ${depth*area*1000} m³.`);}),
 item('water-use',5,'5.3','Irrigation water savings',r=>{const old=n(r,10,50)*100,percent=n(r,1,5)*10;return q(`A farm uses ${old} L of irrigation water. A new system reduces use by ${percent}%. How many liters are saved?`,old*percent/100,`Savings = original use × reduction fraction = ${old} × ${percent/100} = ${old*percent/100} L.`);}),
 item('energy-efficiency',6,'6.3','Energy efficiency',r=>{const input=n(r,4,12)*100,useful=n(r,2,8)*10;return q(`A device takes ${input} J of energy and delivers ${useful} J of useful output. Find efficiency as a percent.`,100*useful/input,`Efficiency = useful output/input × 100 = ${useful}/${input} × 100 ≈ ${(100*useful/input).toFixed(2)}%.`);}),
 item('air-concentration',7,'7.1','Pollutant concentration',r=>{const mass=n(r,2,9),volume=n(r,2,8)*100;return q(`A monitor collects ${mass} mg of a primary pollutant from ${volume} m³ of air. Find the concentration in mg/m³.`,mass/volume,`Concentration = pollutant mass/air volume = ${mass}/${volume} = ${mass/volume} mg/m³.`);}),
 item('water-concentration',8,'8.1','Water contaminant concentration',r=>{const mass=n(r,2,9)*100,volume=n(r,2,8)*10;return q(`A water sample contains ${mass} mg of a contaminant in ${volume} L. Find concentration in mg/L.`,mass/volume,`Concentration = mass/volume = ${mass}/${volume} = ${mass/volume} mg/L.`);}),
 item('emissions',9,'9.1','Emissions reduction',r=>{const old=n(r,2,9)*100,percent=n(r,1,6)*10;return q(`Annual emissions are ${old} metric tons. A policy reduces them by ${percent}%. How many metric tons remain?`,old*(1-percent/100),`Remaining fraction = 1 − ${percent/100}. Multiply by ${old}: ${old*(1-percent/100)} metric tons remain.`);})
];
