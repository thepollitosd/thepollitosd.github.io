import { courses } from './catalog.js';
import { templates, instantiate } from './templates.js';
import { worldHistoryQuestions } from './world-history.js';
// Original recall cards; edit directly and review with the corresponding unit.
const rawCards={
calc:[
`What three conditions make f continuous at a?|f(a) is defined; lim as x→a f(x) exists; the limit equals f(a).
Does a two-sided limit depend on f(a)?|No. It depends on nearby behavior from both sides.
When can the Intermediate Value Theorem be used?|When the function is continuous on the closed interval and the target value lies between its endpoint values.
How do you establish that a two-sided limit does not exist?|Show incompatible one-sided limits, unbounded behavior, or another failure to approach a single finite value.`,
`What is the derivative definition?|f′(a) = lim as h→0 of [f(a+h)−f(a)]/h, if the limit exists.
Does continuity imply differentiability?|No. A corner, cusp, or vertical tangent can prevent differentiability at a continuous point.
What is the product rule?|(fg)′ = f′g + fg′.
What is the quotient rule?|(f/g)′ = (f′g − fg′)/g² where g is nonzero.`,
`What is the chain rule?|For f(g(x)), the derivative is f′(g(x))g′(x).
What extra factor appears when differentiating y² implicitly with respect to x?|2y(dy/dx), because y depends on x.
How do you differentiate an inverse function?|(f⁻¹)′(b) = 1/f′(a) when f(a)=b and f′(a)≠0, under the local inverse conditions.
How do you obtain a second derivative?|Differentiate the first derivative, taking account of any dependence on x.`,
`How do velocity and speed differ?|Velocity is signed position change per time; speed is its magnitude.
What should you do before differentiating a related-rates equation?|Define changing quantities and write a valid relationship among them.
What is the linearization of f at a?|L(x) = f(a) + f′(a)(x−a).
When is L’Hôpital’s rule potentially applicable?|For an appropriate differentiable quotient with indeterminate form 0/0 or ∞/∞ and the rule’s limit conditions.`,
`Where must you check for absolute extrema on a closed interval?|Endpoints and interior critical points, assuming continuity.
What does a positive first derivative imply on an interval?|The function is increasing there.
What establishes an inflection point?|A change in concavity, not just f″ = 0 at one point.
What does the Mean Value Theorem require?|Continuity on [a,b] and differentiability on (a,b).`,
`What does a definite integral represent?|Signed accumulation, with the meaning determined by the integrand and its units.
What is d/dx of ∫ from a to x of f(t) dt?|f(x), where f is continuous.
What is the integration-by-parts identity?|∫u dv = uv − ∫v du.
How must an improper integral be evaluated?|Replace the problematic bound or point with a limit and determine whether the limit converges.`,
`How do you verify a solution of a differential equation?|Differentiate it and substitute into the equation, then check any initial condition.
What is one Euler step?|yₙ₊₁ = yₙ + h·f(xₙ,yₙ), then xₙ₊₁ = xₙ + h.
What can be lost when separating variables?|Equilibrium solutions removed by dividing by a function of y.
What is the carrying capacity in P′ = kP(1−P/K)?|K; growth is maximal at P=K/2 when k and K are positive.`,
`What is average value on [a,b]?|[1/(b−a)]∫ from a to b of f(x) dx.
How do displacement and distance differ?|Displacement integrates velocity; total distance integrates absolute velocity.
What is washer cross-sectional area?|π(R²−r²), with both radii measured from the rotation axis.
How do you set up area between curves?|Integrate top-minus-bottom with respect to x, or right-minus-left with respect to y; split intervals as needed.`,
`How do you find dy/dx for parametric equations?|(dy/dt)/(dx/dt), where dx/dt≠0.
How do you find the parametric second derivative?|Differentiate dy/dx with respect to t, then divide by dx/dt.
How is vector speed calculated?|Take the magnitude of the velocity vector.
What is the polar area formula?|A = ½∫ r(θ)² dθ over bounds that trace the desired region appropriately.`,
`If terms of a series tend to zero, must the series converge?|No. The harmonic series is a counterexample.
When does an infinite geometric series converge?|When the common ratio has magnitude less than one; its sum is a/(1−r).
What remains after finding a power series radius?|Test each endpoint separately to determine the interval.
What bounds the alternating-series remainder?|The magnitude of the first omitted term, when the terms decrease to zero.`
],
chem:[
`How do mass and moles connect?|n = mass / molar mass, with compatible units.
How is average atomic mass calculated?|Sum each isotope’s mass times its fractional abundance.
Why does ionization energy generally increase across a period?|Increasing effective nuclear attraction generally holds valence electrons more tightly, with subshell and pairing exceptions.
What does photoelectron spectroscopy probe?|Electron binding energies and relative populations of occupied electronic environments.`,
`How is formal charge calculated?|Valence electrons − nonbonding electrons − half of bonding electrons.
Does a polar bond guarantee a polar molecule?|No. Molecular geometry can make bond dipoles cancel.
How do resonance structures relate to the real molecule?|They are alternative representations of one delocalized electronic structure, not separate forms rapidly switching.
Why can metals conduct electricity?|Their bonding permits mobile, delocalized electrons.`,
`What temperature scale is required in PV=nRT?|Kelvin.
What is molarity?|Moles of solute per liter of solution.
What does Beer–Lambert law relate?|Absorbance A = εℓc for appropriate experimental conditions.
What changes during dilution of a fixed solute sample?|Solution volume and concentration change; solute moles remain constant.`,
`What must be balanced in a net ionic equation?|Both atoms and total electric charge.
What determines the limiting reactant?|The reactant that permits the smallest product amount under balanced stoichiometry.
What is percent yield?|Actual yield / theoretical yield × 100%.
What are spectator ions?|Ions present without net chemical change, omitted from the net ionic equation.`,
`Can the overall balanced equation usually determine a rate law?|No. The rate law generally requires experimental evidence or a justified mechanism.
What does a catalyst change?|The pathway and activation barrier; it does not change the reaction’s equilibrium constant at fixed temperature.
What is first-order half-life?|t½ = ln(2)/k, independent of initial concentration.
How does increasing temperature usually affect reaction rate?|It increases the fraction of collisions able to overcome the activation barrier.`,
`When is q positive for the system?|When the system absorbs heat.
What is the calorimetry equation for a temperature change?|q = mcΔT, or q = CΔT using total heat capacity.
How do bond enthalpies estimate reaction enthalpy?|Sum energies to break bonds and subtract energies released in forming bonds.
What happens to ΔH when a reaction is reversed?|Its sign reverses; scaling the reaction also scales ΔH.`,
`What is equal at dynamic equilibrium?|Forward and reverse reaction rates, not necessarily reactant and product concentrations.
How does Q<K predict change?|The net reaction proceeds forward toward equilibrium.
Which species are omitted from equilibrium expressions?|Pure solids and pure liquids, whose activities are treated as one.
What can change K for a given reaction?|Temperature; concentration or pressure disturbances alone do not change K.`,
`How do strong and concentrated differ?|Strong describes extensive ionization; concentrated describes a large amount of solute per solution volume.
What is the pH–pOH relationship at 25 °C?|pH + pOH = 14.00.
What makes a buffer?|Significant amounts of a weak acid and its conjugate base, or a weak base and its conjugate acid.
What is the Henderson–Hasselbalch equation?|pH = pKa + log([A⁻]/[HA]) under appropriate buffer assumptions.`,
`What determines thermodynamic favorability at constant temperature and pressure?|The sign of ΔG; a negative value favors the forward direction under the stated conditions.
Does thermodynamic favorability mean a fast reaction?|No. Activation barriers determine kinetic accessibility.
How do E°cell and ΔG° relate?|ΔG° = −nFE°cell.
How do you find moles deposited during electrolysis?|Find Q=It, divide by F for electron moles, then divide by electrons per deposited particle.`
],
apush:[
`Why avoid describing all pre-contact Native societies as identical?|They differed in environments, economies, languages, institutions, and cultural practices.
What was the Columbian Exchange?|Movement of organisms, diseases, goods, and people between previously separated hemispheres after sustained contact.
How did disease affect colonial power relations?|Demographic losses disrupted Native communities and could weaken resistance, alongside violence and dispossession.
How did Native peoples respond to colonization?|Through varied combinations of diplomacy, adaptation, alliance, migration, and resistance.`,
`How did colonial regional economies differ?|New England mixed farming and maritime activity; the Chesapeake emphasized tobacco; other regions developed distinct staples and trade.
What was mercantilism’s imperial purpose?|Organizing colonial trade and production to benefit the empire’s economic power.
Why did slavery become hereditary in colonial law?|Colonial elites codified racialized status and labor control across generations.
How did the First Great Awakening affect authority?|Revivalism challenged established religious leadership and widened evangelical participation.`,
`Why did the Seven Years’ War help produce an imperial crisis?|Expanded British debt and territory encouraged new taxation and administrative policies.
What weakness distinguished the Articles from the Constitution?|The confederation lacked an independent national taxing power and strong enforcement capacity.
Why did Anti-Federalists seek a bill of rights?|They feared concentrated national authority and wanted explicit protections for liberties.
Did the Revolution eliminate social inequality?|No. Revolutionary ideals coexisted with slavery, gender exclusions, and dispossession.`,
`What connected the Market Revolution’s changes?|Transportation, commercial agriculture, factories, and wage labor linked markets more closely.
Who was excluded from much Jacksonian democratization?|Most women, enslaved people, many free Black people, and Native peoples.
How did revivalism connect with reform?|Religious commitments encouraged voluntary efforts to reshape moral and social life.
How did cotton growth affect slavery?|Profitability and expanding cultivation increased enslaved labor and forced internal migration.`,
`Why did territorial expansion intensify sectional conflict?|New territories raised disputes over slavery’s expansion and political power.
What limited the Emancipation Proclamation’s immediate scope?|It applied to designated areas in rebellion and relied on wartime enforcement.
What did Reconstruction amendments change?|They established abolition, national citizenship and equal protection, and racial voting protections.
Why did Reconstruction’s gains remain vulnerable?|Violence, discriminatory practices, hostile institutions, and declining federal enforcement undermined rights.`,
`How did vertical and horizontal integration differ?|Vertical integration combined production stages; horizontal integration consolidated competitors.
What linked farmers’ and workers’ reform demands?|Both challenged aspects of concentrated economic power, though their goals and strategies varied.
What did allotment under the Dawes Act do?|It divided tribal landholdings and facilitated major Native land loss.
How did industrial growth coexist with inequality?|Rising output and wealth also accompanied dangerous labor, uneven opportunity, and concentrated corporate power.`,
`What tension did imperial expansion create?|Colonial rule challenged national claims about consent and self-government.
How did war reshape federal authority?|Mobilization expanded military, fiscal, regulatory, and sometimes coercive domestic powers.
What did the New Deal change?|It expanded federal responsibility for relief, recovery, reform, and social insurance without ending all inequality.
How did the Great Migration affect society?|It expanded Black urban communities and changed labor, culture, and political organizing.`,
`What was containment?|A strategy to limit the expansion of Soviet influence and communism.
What strategies advanced civil rights?|Litigation, grassroots organization, direct action, electoral pressure, and federal legislation.
Why distinguish legal gains from full equality?|Enforcement gaps and social and economic inequalities could persist after legal change.
How did Vietnam and Watergate affect institutions?|They contributed to distrust and debates over executive power and accountability.`,
`What characterized the late twentieth-century conservative coalition?|Market-oriented policy preferences combined with varied anticommunist and social conservative movements.
What changed with the Soviet Union’s dissolution?|The bipolar Cold War structure ended, changing US global power and strategic challenges.
Why did globalization generate conflicting responses?|It created commercial opportunities while exposing some workers and communities to disruption.
What recurring tension shaped post-September 11 policy?|Debates over national security powers and protections for privacy and civil liberties.`
]};
rawCards.calca=rawCards.calc.slice(0,8);
rawCards.bio=[
`Why is water polar?|Oxygen attracts shared electrons more strongly and the molecule has a bent shape, creating partial charges.\nWhat reaction joins monomers into a polymer by removing water?|Dehydration synthesis.\nWhat are proteins built from?|Amino acids joined by peptide bonds.\nWhat is the primary structure of a protein?|Its linear sequence of amino acids.`,
`What does the fluid mosaic model describe?|A flexible phospholipid bilayer with embedded and associated proteins.\nHow does diffusion move particles?|Net movement down a concentration gradient without direct cellular energy input.\nWhat does osmosis describe?|Net water movement across a selectively permeable membrane.\nWhat is an organelle?|A specialized cellular structure that performs particular functions.`,
`How do enzymes affect activation energy?|They lower the activation energy of a reaction without being consumed.\nWhat is the role of ATP in cells?|It transfers usable chemical energy to cellular processes.\nWhere does the Calvin cycle occur in plants?|In the chloroplast stroma.\nWhat is the main purpose of cellular respiration?|Transfer energy from organic molecules to ATP through redox reactions.`,
`What is a signal transduction pathway?|A series of molecular events that converts signal detection into a cellular response.\nWhat is negative feedback?|A response that counteracts the initial change and tends to stabilize a system.\nWhat happens during mitosis?|Duplicated chromosomes are separated into two nuclei.\nWhy are cell-cycle checkpoints important?|They regulate progression and can delay division when conditions or DNA are not suitable.`,
`What creates new allele combinations in meiosis?|Crossing over and independent assortment.\nWhat is segregation in Mendelian inheritance?|The two alleles for a gene separate into different gametes.\nWhat is incomplete dominance?|A heterozygote has an intermediate phenotype for a trait.\nHow does independent assortment arise?|Homologous chromosome pairs orient independently during meiosis I, when genes are unlinked.`,
`What is transcription?|Synthesis of RNA using a DNA template.\nWhat is translation?|Ribosomes use mRNA codons to assemble a polypeptide.\nWhat is a mutation?|A change in genetic material; its effect depends on context.\nHow can cells regulate gene expression?|By controlling transcription, RNA processing, translation, or protein activity.`,
`What is natural selection?|Differential reproductive success associated with heritable variation in a population.\nWhat does Hardy–Weinberg equilibrium provide?|A model predicting allele frequencies under assumptions of no evolutionary change.\nWhat is a phylogeny?|A hypothesis about evolutionary relationships among organisms or groups.\nWhat is speciation?|Evolution of reproductive isolation that results in distinct species.`,
`What limits population growth in logistic models?|Environmental carrying capacity.\nHow does energy move through trophic levels?|Energy is transferred with losses at each step, often as heat.\nWhat is biodiversity?|Variation in life among genes, species, and ecosystems.\nWhat is an ecological disturbance?|An event that changes community structure or ecosystem processes.`
];
rawCards.precalc=[
`What does the degree of a polynomial reveal about end behavior?|The leading term and whether its degree is even or odd determine end behavior.\nWhat is the multiplicity of a zero?|The number of times its associated factor occurs.\nWhat is a vertical asymptote of a rational function?|A vertical line near which function values grow without bound, typically after common factors are canceled.\nWhat does a hole indicate in a rational function?|A removable discontinuity from a common factor in the original expression.`,
`How do exponential functions commonly model change?|The variable appears in the exponent and the function models multiplicative change.\nWhat is the inverse of an exponential function?|A logarithmic function with corresponding base.\nWhat is the domain of log_b(x)?|x>0, for b>0 and b≠1.\nHow can an exponential equation with common bases be solved?|Rewrite both sides with a common base and equate exponents, while checking restrictions.`,
`What is the period of sin(x) in radians?|2π.\nHow are degrees converted to radians?|Multiply degrees by π/180.\nWhat are the coordinates on the unit circle at angle θ?| (cos θ, sin θ).\nHow are polar and Cartesian coordinates related?|x=r cos θ and y=r sin θ.`,
`What does a vector's magnitude represent?|Its length, computed from the square root of the sum of squared components.\nWhen can a matrix have an inverse?|When it is square and has nonzero determinant.\nWhat is a parametric representation?|Coordinates such as x and y expressed as functions of a parameter, often t.\nHow can a matrix act as a function?|It maps an input vector to an output vector through matrix multiplication.`
];
rawCards.apgov=[
`What is popular sovereignty?|Governmental authority comes from the people. The Constitution begins with “We the People” and establishes representative institutions.\nHow does republicanism differ from direct democracy?|Citizens elect representatives to make public decisions; elections and constitutional limits shape their authority.\nWhat problem did the Articles of Confederation reveal about national power?|Congress lacked reliable power to tax and regulate interstate commerce, limiting its capacity to address shared problems.\nHow did the Great Compromise shape Congress?|It created a House apportioned by population and a Senate with equal representation for each state.`,
`What is one enumerated power of Congress?|Congress may tax, borrow, regulate interstate commerce, declare war, and make laws necessary and proper to carry out its listed powers.\nHow does a congressional committee affect lawmaking?|Committees hold hearings, revise bills, and decide which proposals advance for floor consideration.\nWhat is the president’s role in the legislative process?|The president may sign or veto bills; Congress can override a veto with a two-thirds vote in each chamber.\nHow does judicial review constrain federal policy?|Courts may refuse to enforce laws or executive actions they find unconstitutional in a case before them.`,
`What protections does the First Amendment provide?|It protects religion, speech, press, assembly, and petition, subject to constitutional tests that vary by context.\nWhat does the Fourth Amendment generally require for a search warrant?|Probable cause and particularity describing the place to be searched and persons or things to be seized.\nWhat did the Fourteenth Amendment establish about citizenship?|It defines national and state citizenship by birth or naturalization and prohibits states from denying due process or equal protection.\nWhat principle did Brown v. Board of Education apply?|The Court held state-sponsored racial segregation in public schools unconstitutional under the Equal Protection Clause.`,
`What is political socialization?|The lifelong process through which people acquire political values and orientations from family, schools, peers, media, and experiences.\nWhat does a representative sample allow a pollster to estimate?|It supports an estimate of a population’s views, subject to sampling error, wording, and nonresponse limitations.\nHow does the median voter model describe party competition?|Under simplified assumptions, candidates may move toward the preferences of the median voter to gain electoral support.\nWhat is the difference between liberal and conservative economic preferences in the United States?|Liberals more often support an active federal role in reducing inequality; conservatives more often favor lower taxes and less regulation, with variation among individuals.`,
`What is a linkage institution?|A mechanism such as parties, elections, interest groups, or media that connects citizens to government.\nHow do political parties differ from interest groups?|Parties nominate candidates and seek governing power; interest groups try to influence policy without usually nominating candidates.\nWhat is the main difference between a PAC and a super PAC?|A traditional PAC may contribute within legal limits to candidates; an independent expenditure-only committee may raise and spend unlimited funds independently but cannot coordinate with campaigns.\nWhy does voter turnout differ across elections?|Salience, competitiveness, registration rules, mobilization, and voter resources can change participation rates.`
];
const cardPrompts={
 apworld:['What historical process helps explain {topic}?','How would you compare two regions using {topic}?','What is one cause or consequence associated with {topic}?','What evidence could support a claim about {topic}?'],
 macro:['Which model best represents a change involving {topic}?','How does a shift in {topic} affect equilibrium in the relevant market?','What is one short-run and one long-run effect related to {topic}?','Which variables and assumptions should be labeled when analyzing {topic}?'],
 physics1:['How would you define a system to analyze {topic}?','Which representation helps explain {topic}, and what does it show?','What conservation law or force relationship can model {topic}?','Which units and assumptions should accompany calculations about {topic}?'],
 physicscm:['How would you define a system to analyze {topic}?','Which representation helps explain {topic}, and what does it show?','What conservation law or force relationship can model {topic}?','Which units and assumptions should accompany calculations about {topic}?'],
 csa:['How would you trace program state while using {topic}?','What boundary case should a test include for {topic}?','How can you explain the behavior of {topic} step by step?','What design choice makes {topic} easier to test or maintain?'],
 csp:['How can a computing system represent or process {topic}?','What privacy, access, or reliability concern can arise with {topic}?','What example could illustrate the role of {topic} in a computing innovation?','How would you test whether an approach to {topic} works as intended?']
};
for(const c of courses)if(c.id==='apworld')rawCards[c.id]=c.units.map(u=>worldHistoryQuestions.filter(q=>q.unit===u.number).slice(0,4).map(q=>`${q.prompt}|${q.choices.find(choice=>choice.id===q.answer.value)?.label||q.answer.value}. ${q.explanation}`).join('\n'));
for(const c of courses)if(!rawCards[c.id]&&c.id!=='apush')rawCards[c.id]=c.units.map(u=>{
 const bank=templates.filter(t=>t.courseId===c.id&&t.unit===u.number);
 if(bank.length)return Array.from({length:4},(_,i)=>{const q=instantiate(bank[i%bank.length],`study-card-${c.id}-${u.number}-${i}`);return `${q.prompt}|${q.answer.type==='choice'?q.choices.find(x=>x.id===q.answer.value)?.label:q.answer.value}. ${q.explanation}`;}).join('\n');
 const topics=u.topics;
 return topics.slice(0,4).map((t,i)=>`${cardPrompts[c.id][i].replace('{topic}',t.name)}|${t.name} is a required focus in ${u.title}. Use the relevant course framework, evidence, and model to explain it; check assumptions and connect the reasoning to the question.`).join('\n');
});
export function recallCards(courseId,unit){return rawCards[courseId][unit-1].split('\n').map((line,i)=>{const[prompt,explanation]=line.split('|');return{id:`${courseId}-u${unit}-recall-${i+1}`,prompt,explanation,review:'draft'};});}
export const historyWritten = [
 ['Explain how European contact changed Native societies from 1491 to 1607. Identify one significant continuity as well as two changes.','European contact transformed Native societies through epidemic disease and new colonial labor systems, but Indigenous peoples continued to make strategic political choices. Before contact, varied communities already maintained agricultural and trade networks. After 1492, smallpox and other diseases caused devastating losses, while Spanish encomiendas imposed tribute and labor demands. These developments disrupted existing communities and supported colonial extraction. Yet Native alliances, negotiation, and resistance continued to shape outcomes; the Spanish conquest of the Mexica empire depended partly on Indigenous allies. Change was therefore profound but did not eliminate Indigenous agency or produce identical experiences everywhere.'],
 ['Compare the development of the Chesapeake and New England colonies from 1607 to 1754. Address economy and society.','Both regions developed English colonial institutions on Native lands, but their dominant economic and religious patterns differed. Chesapeake tobacco cultivation encouraged large landholdings and intensive labor demand, initially involving indentured servants and increasingly enslaved Africans. Many New England communities instead combined family farming with fishing, shipbuilding, and trade. Puritan congregations also exercised a stronger role in the early organization of Massachusetts towns. These contrasts reflected different environments, migration patterns, and settlement purposes. Neither region was economically isolated or socially equal: both participated in Atlantic networks, and slavery existed beyond the plantation colonies.'],
 ['Explain how disputes over political authority changed between the imperial crisis and the early republic, 1754–1800.','Disputes shifted from resistance to imperial authority toward disagreement about the scope of a newly independent national government. British revenue measures after the Seven Years’ War provoked claims that taxation without colonial representation violated rights. Independence resolved the question of British sovereignty but not the distribution of American power. The Articles’ weak fiscal capacity encouraged a Constitution with stronger federal institutions. Hamilton’s national bank then divided supporters of broad implied powers from critics favoring narrower national authority. Across these changes, fear of concentrated power remained influential, visible in demands for a Bill of Rights and opposition to the Alien and Sedition Acts.'],
 ['Evaluate the extent to which political participation expanded during the early nineteenth century, 1800–1848.','Political participation expanded substantially for white men while major exclusions persisted. Many states reduced property qualifications, and competitive parties mobilized larger electorates. This made politics more accessible to white men who lacked substantial wealth. Yet expanded participation did not establish universal democracy. Enslaved people remained excluded, and many states restricted free Black voting. Women lacked general access to the ballot, prompting demands such as those expressed at Seneca Falls in 1848. Indian removal further demonstrated that majoritarian electoral politics could coexist with coercion against Native nations. The period’s democratization was therefore significant but racially and gender bounded.'],
 ['Explain how the Civil War and Reconstruction transformed citizenship while leaving important limits, 1844–1877.','The Civil War and Reconstruction fundamentally changed the constitutional position of formerly enslaved people, but enforcement and power remained contested. The Thirteenth Amendment abolished slavery with a punishment exception; the Fourteenth established national citizenship and equal protection; and the Fifteenth barred racial grounds for denying voting rights. Black participation in Reconstruction governments showed that these changes could alter political life. However, white supremacist violence and discriminatory policies obstructed their exercise. The retreat of federal enforcement, including troop withdrawal in 1877, helped opponents consolidate power. Constitutional transformation was thus more durable than the immediate protection of equal citizenship.'],
 ['Compare responses by industrial workers and farmers to economic change in the late nineteenth century.','Workers and farmers both organized against economic insecurity and concentrated power, but they often used different institutions and demands. Skilled workers in the American Federation of Labor emphasized wages, hours, and workplace bargaining. Strikes such as Pullman demonstrated both collective resistance and employers’ ability to draw on federal intervention. Farmers’ alliances and the Populist Party instead pursued cooperative organization, railroad regulation, and monetary reform intended to ease debt and improve market conditions. These movements shared criticism of unequal power but were divided by occupation, race, strategy, and party politics. Their limited immediate success nevertheless helped place economic reform on the national agenda.'],
 ['Evaluate how the New Deal changed the federal government’s economic role during the Great Depression.','The New Deal significantly expanded federal responsibility for economic security and regulation without replacing private capitalism. Bank failures and mass unemployment undermined confidence in existing institutions. Federal deposit insurance addressed insecurity in banking, while Social Security established lasting old-age and unemployment insurance programs. The Wagner Act strengthened protections for many workers seeking collective bargaining. These policies made the federal government a more direct participant in citizens’ economic lives. Their reach was uneven, however: exclusions left many agricultural and domestic workers outside important protections, and discrimination shaped access. The New Deal’s expansion was lasting but incomplete.'],
 ['Explain how civil rights activists achieved changes in federal policy from 1945 to 1980, while identifying one limitation.','Civil rights gains resulted from interaction between grassroots mobilization, legal challenges, and federal action. Litigation culminated in Brown’s rejection of school segregation, but resistance showed that court decisions alone were insufficient. The Montgomery bus boycott and later direct-action campaigns increased pressure on public institutions. Organizing for voting rights, including the campaign in Selma, helped build support for the Voting Rights Act of 1965. Together with the Civil Rights Act of 1964, these laws expanded national enforcement against discrimination. Yet legal change did not by itself end residential segregation or economic inequality, and implementation remained contested.'],
 ['Explain one way globalization changed the US economy after 1980 and evaluate why its effects were debated.','Globalization increased the integration of the US economy with international production and trade, producing both opportunities and disruption. NAFTA reduced barriers among the United States, Canada, and Mexico, encouraging cross-border exchange and investment. At the same time, some manufacturing communities faced job loss as firms reorganized production, alongside changes caused by automation. Consumers and internationally connected businesses could benefit from lower costs and wider markets, while displaced workers experienced concentrated losses. These uneven effects help explain why aggregate economic growth did not settle political debates over trade, labor standards, and the government’s responsibility to affected communities.']
];
