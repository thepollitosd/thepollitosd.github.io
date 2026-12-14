import { editorial } from './reviews.js';
import { statisticsUnits } from './statistics.js';
import { environmentalUnits } from './environmental-science.js';
import { psychologyUnits } from './psychology.js';
import { artDesignUnits } from './art-design.js';
import { additionalUnits } from './additional-courses.js';
export const CONTENT_VERSION = '2026.12.14-bank.1';
export const FRAMEWORK_CHECKED = '2026-12-13';
// Topic outlines are an authoring inventory, not a certification of complete coverage.
const calculus = [
 ['Limits and continuity','Change at an instant|Limit notation|Limits from graphs|Limits from tables|Algebraic limit laws|Algebraic manipulation|Selecting limit methods|Squeeze theorem|Multiple representations|Types of discontinuity|Continuity at a point|Continuity on intervals|Removing discontinuities|Infinite limits|Limits at infinity|Intermediate Value Theorem'],
 ['Differentiation: definition and fundamental properties','Average and instantaneous rates|Derivative definition and notation|Estimating derivatives|Differentiability and continuity|Power rule|Sum and constant multiple rules|Trigonometric, exponential, logarithmic derivatives|Product rule|Quotient rule|Other trigonometric derivatives'],
 ['Differentiation: composite, implicit, and inverse functions','Chain rule|Implicit differentiation|Inverse functions|Inverse trigonometric functions|Selecting derivative methods|Higher-order derivatives'],
 ['Contextual applications of differentiation','Interpreting derivatives|Position, velocity, acceleration|Rates in context|Introduction to related rates|Solving related rates|Linearization|L’Hôpital’s rule'],
 ['Analytical applications of differentiation','Mean Value Theorem|Extreme Value Theorem and critical points|Increasing and decreasing|First derivative test|Candidates test|Concavity|Second derivative test|Sketching graphs|Connecting f, f′, and f″|Introduction to optimization|Solving optimization|Implicit relations'],
 ['Integration and accumulation of change','Accumulation|Riemann sums|Integral notation|FTC and accumulation functions|Behavior of accumulation functions|Integral properties|FTC evaluation|Antiderivatives|Substitution|Long division and completing the square|Integration by parts|Linear partial fractions|Improper integrals|Selecting integration methods'],
 ['Differential equations','Modeling with differential equations|Verifying solutions|Slope fields|Reasoning with slope fields|Euler’s method|Separation of variables|Initial conditions|Exponential models|Logistic models'],
 ['Applications of integration','Average value|Motion with integrals|Accumulation in context|Area between y-functions|Area between x-functions|Multiple intersections|Square and rectangular cross sections|Triangular and semicircular cross sections|Disc method|Disc method around other axes|Washer method|Washers around other axes|Arc length and distance'],
 ['Parametric equations, polar coordinates, and vector-valued functions','Parametric derivatives|Parametric second derivatives|Parametric arc length|Vector derivatives|Vector integrals|Planar motion|Polar derivatives|Area of a polar region|Area between polar curves'],
 ['Infinite sequences and series','Convergence and divergence|Geometric series|nth-term test|Integral test|Harmonic and p-series|Comparison tests|Alternating series test|Ratio test|Absolute and conditional convergence|Alternating series error|Taylor polynomials|Lagrange error bound|Power series radius and interval|Taylor and Maclaurin series|Representing functions as power series']
];
const chemistry = [
 ['Atomic structure and properties','Moles and molar mass|Mass spectra|Composition of pure substances|Composition of mixtures|Atomic structure and electron configuration|Photoelectron spectroscopy|Periodic trends|Valence electrons and ionic compounds'],
 ['Compound structure and properties','Chemical bonds|Potential energy and bond length|Ionic solids|Metals and alloys|Lewis diagrams|Resonance and formal charge|VSEPR and hybridization'],
 ['Properties of substances and mixtures','Intermolecular forces|Properties of solids|Solids, liquids, and gases|Ideal gas law|Kinetic molecular theory|Deviations from ideal gases|Solutions and mixtures|Representations of solutions|Separation techniques|Solubility|Spectroscopy and electromagnetic spectrum|Photoelectric effect|Beer–Lambert law'],
 ['Chemical reactions','Introduction to reactions|Net ionic equations|Representations of reactions|Physical and chemical changes|Stoichiometry|Titration|Types of reactions|Acid–base reactions|Oxidation–reduction reactions'],
 ['Kinetics','Reaction rates|Rate laws|Concentration over time|Elementary reactions|Collision model|Reaction energy profiles|Reaction mechanisms|Mechanisms and rate laws|Steady-state approximation|Multistep energy profiles|Catalysis'],
 ['Thermochemistry','Endothermic and exothermic processes|Energy diagrams|Heat transfer and thermal equilibrium|Heat capacity and calorimetry|Phase changes|Reaction enthalpy|Bond enthalpies|Formation enthalpies|Hess’s law'],
 ['Equilibrium','Introduction to equilibrium|Direction of reversible reactions|Reaction quotient and equilibrium constant|Calculating K|Magnitude of K|Properties of K|Equilibrium concentrations|Representations of equilibrium|Le Châtelier’s principle|Q and Le Châtelier|Solubility equilibria|Common-ion effect|pH and solubility|Free energy of dissolution'],
 ['Acids and bases','Introduction to acids and bases|pH and pOH|Weak acids and bases|Acid–base reactions and buffers|Acid–base titrations|Molecular structure and acid strength|pH, pKa, and buffers|Properties of buffers|Henderson–Hasselbalch equation|Buffer capacity|pH and pKa relationships'],
 ['Thermodynamics and electrochemistry','Entropy|Absolute entropy and entropy change|Gibbs free energy|Thermodynamic and kinetic control|Free energy and equilibrium|Coupled reactions|Galvanic and electrolytic cells|Cell potential and free energy|Cell potential under nonstandard conditions|Electrolysis and Faraday’s law']
];
const history = [
 ['1491–1607','Contextualization|Native societies before contact|European exploration|Columbian Exchange and Spanish exploration|Labor, slavery, and caste|Cultural interactions|Causation'],
 ['1607–1754','Contextualization|European colonization|British colonial regions|Transatlantic trade|Native–European interactions|Slavery in British colonies|Colonial society and culture|Comparison'],
 ['1754–1800','Contextualization|Seven Years’ War|Taxation without representation|Philosophical foundations|American Revolution|Influence of revolutionary ideals|Articles of Confederation|Constitutional Convention and ratification|Constitution|Early republic|National identity|Movement in the early republic|Continuity and change'],
 ['1800–1848','Contextualization|Jefferson and democracy|Regional interests|America on the world stage|Market Revolution industrialization|Market Revolution society|Expanding democracy|Jackson and federal power|American culture|Second Great Awakening|Reform|African Americans in the early republic|Southern society|Causation'],
 ['1844–1877','Contextualization|Manifest Destiny|Mexican–American War|Compromise of 1850|Sectional conflict|Failure of compromise|Election of 1860 and secession|Civil War military conflict|Civil War government policy|Reconstruction|Failure of Reconstruction|Comparison'],
 ['1865–1898','Contextualization|Westward expansion and economics|Westward expansion and society|The New South|Technological innovation|Industrial capitalism|Labor|Immigration and migration|Responses to immigration|Middle class|Reform|Government|Gilded Age politics|Continuity and change'],
 ['1890–1945','Contextualization|Imperialism debates|Spanish–American War|Progressives|World War I diplomacy|World War I home front|1920s innovation|1920s culture|Great Depression|New Deal|Interwar foreign policy|World War II mobilization|World War II military|Postwar diplomacy|Comparison'],
 ['1945–1980','Contextualization|Cold War|Red Scare|Postwar economy|Postwar culture|Early civil rights movement|America as a world power|Vietnam War|Great Society|African American civil rights|Expanding civil rights|Youth culture|Environment|Society in transition|Continuity and change'],
 ['1980–present','Contextualization|Reagan and conservatism|End of the Cold War|Changing economy|Migration and immigration|Challenges of the 21st century|Causation']
];
const biology = [
 ['Chemistry of Life','Structure of Water and Hydrogen Bonding|Elements of Life|Introduction to Macromolecules|Carbohydrates|Lipids|Nucleic Acids|Proteins'],
 ['Cells','Cell Structure and Function|Cell Size|Plasma Membrane|Membrane Permeability|Membrane Transport|Facilitated Diffusion|Tonicity and Osmoregulation|Mechanisms of Transport|Cell Compartmentalization|Origins of Cell Compartmentalization'],
 ['Cellular Energetics','Enzymes|Environmental Impacts on Enzyme Function|Cellular Energy|Photosynthesis|Cellular Respiration'],
 ['Cell Communication and Cell Cycle','Cell Communication|Introduction to Signal Transduction|Signal Transduction Pathways|Feedback|Cell Cycle|Regulation of Cell Cycle'],
 ['Heredity','Meiosis|Meiosis and Genetic Diversity|Mendelian Genetics|Non-Mendelian Genetics|Environmental Effects on Phenotype'],
 ['Gene Expression and Regulation','DNA and RNA Structure|DNA Replication|Transcription and RNA Processing|Translation|Regulation of Gene Expression|Gene Expression and Cell Specialization|Mutations|Biotechnology'],
 ['Natural Selection','Introduction to Natural Selection|Natural Selection|Artificial Selection|Population Genetics|Hardy-Weinberg Equilibrium|Evidence of Evolution|Common Ancestry|Continuing Evolution|Phylogeny|Speciation|Variations in Populations|Origins of Life on Earth'],
 ['Ecology','Responses to the Environment|Energy Flow Through Ecosystems|Population Ecology|Effect of Density on Populations|Community Ecology|Biodiversity|Disruptions in Ecosystems']
];
const precalculus = [
 ['Polynomial and Rational Functions','Change in Tandem|Rates of Change|Rates of Change in Linear and Quadratic Functions|Polynomial Functions and Rates of Change|Polynomial Functions and Complex Zeros|Polynomial Functions and End Behavior|Rational Functions and End Behavior|Rational Functions and Zeros|Rational Functions and Vertical Asymptotes|Rational Functions and Holes|Equivalent Representations of Polynomial and Rational Expressions|Transformations of Functions|Function Model Selection and Assumption Articulation|Function Model Construction and Application'],
 ['Exponential and Logarithmic Functions','Change in Arithmetic and Geometric Sequences|Change in Linear and Exponential Functions|Exponential Functions|Exponential Function Manipulation|Exponential Function Context and Data Modeling|Competing Function Model Validation|Composition of Functions|Inverse Functions|Logarithmic Expressions|Inverses of Exponential Functions|Logarithmic Functions|Logarithmic Function Manipulation|Exponential and Logarithmic Equations and Inequalities|Logarithmic Function Context and Data Modeling|Semi-log Plots'],
 ['Trigonometric and Polar Functions','Periodic Phenomena|Sine, Cosine, and Tangent|Sine and Cosine Function Values|Sine and Cosine Function Graphs|Sinusoidal Functions|Sinusoidal Function Transformations|Sinusoidal Function Context and Data Modeling|The Tangent Function|Inverse Trigonometric Functions|Trigonometric Equations and Inequalities|The Secant, Cosecant, and Cotangent Functions|Equivalent Representations of Trigonometric Functions|Trigonometry and Polar Coordinates|Polar Function Graphs|Rates of Change in Polar Functions'],
 ['Functions Involving Parameters, Vectors, and Matrices','Parametric Functions|Parametric Functions Modeling Planar Motion|Parametric Functions and Rates of Change|Parametrically Defined Circles and Lines|Implicitly Defined Functions|Conic Sections|Parametrization of Implicitly Defined Functions|Vectors|Vector-Valued Functions|Matrices|The Inverse and Determinant of a Matrix|Linear Transformations and Matrices|Matrices as Functions|Matrices Modeling Contexts']
];
const worldHistory = [
 ['The Global Tapestry','East Asia c. 1200–1450|Dar al-Islam c. 1200–1450|South and Southeast Asia c. 1200–1450|State building in the Americas|State building in Africa|Europe c. 1200–1450'],
 ['Networks of Exchange','Silk Roads|Mongol Empire and Eurasian integration|Indian Ocean trade|Trans-Saharan trade|Cultural consequences of exchange|Environmental consequences of exchange'],
 ['Land-Based Empires','Empires expand|Empires administer|Belief systems and imperial rule|Comparing land-based empires|Challenges to imperial authority|Continuity and change in land empires'],
 ['Transoceanic Interconnections','Technological innovations|Exploration and conquest|Columbian Exchange|Maritime empires|Economic systems and coerced labor|Social hierarchies|Resistance and adaptation'],
 ['Revolutions','Scientific Revolution and Enlightenment|Nationalism|Revolutions in the Atlantic world|Industrial Revolution begins|Industrialization spreads|Technology and social change'],
 ['Consequences of Industrialization','Industrial economies|State expansion|Imperialism|Economic imperialism|Causes of migration|Effects of migration|Social effects of industrialization'],
 ['Global Conflict','Shifting power after 1900|Causes of World War I|Conducting World War I|Interwar economic instability|Causes of World War II|Conducting World War II|Mass atrocities and genocide'],
 ['Cold War and Decolonization','Setting the stage for the Cold War|Superpower tensions|Cold War conflicts|Decolonization|Newly independent states|Global resistance movements|End of the Cold War'],
 ['Globalization','Advances in technology and exchange|Global economic institutions|Migration in a global age|Global popular culture|Backlash against globalization|Environmental consequences|Globalization and change']
];
const government = [
 ['Foundations of American Democracy','Principles of democracy|Types of democracy|Challenges of the Articles of Confederation|Constitutional compromises|Ratification debate|Separation of powers|Federalism|Constitutional interpretation|Federalism in practice'],
 ['Interactions Among Branches of Government','Congressional structure and powers|Congressional elections and representation|Presidential powers|Bureaucracy|Federal courts|Supreme Court decision making|Checks and balances|Policy making|Congress and the presidency'],
 ['Civil Liberties and Civil Rights','Bill of Rights|First Amendment freedoms|Second Amendment|Fourteenth Amendment and equal protection|Civil rights legislation|Balancing liberty and public order|Due process|Equal protection and policy'],
 ['American Political Ideologies and Beliefs','Political socialization|Political ideologies|Public opinion|Measuring public opinion|Political beliefs and behavior|Ideology and policy|Economic policy preferences'],
 ['Political Participation','Voting rights and behavior|Political parties|Elections and campaigns|Interest groups|Political action committees|Media and politics|Linkage institutions|Political participation and policy']
];
const macro = [
 ['Basic Economic Concepts','Scarcity and choice|Opportunity cost|Production possibilities|Comparative advantage and trade|Supply and demand|Market equilibrium|Changes in equilibrium|Circular flow'],
 ['Economic Indicators and the Business Cycle','Gross domestic product|Unemployment|Inflation|Price indices|Business cycles|Real and nominal values|Economic growth'],
 ['National Income and Price Determination','Aggregate demand|Short-run aggregate supply|Long-run aggregate supply|Equilibrium output and price level|Fiscal policy|Spending and tax multipliers|Automatic stabilizers|Phillips curve'],
 ['Financial Sector','Financial assets and interest rates|Money and banking|Money creation|Money market|Monetary policy|Loanable funds market|Inflation and interest rates'],
 ['Long-Run Consequences of Stabilization Policies','Economic growth|Productivity and capital|Fiscal policy and public debt|Monetary policy effects|Short-run and long-run tradeoffs|Exchange rates and policy interaction'],
 ['Open Economy—International Trade and Finance','Balance of payments|Foreign exchange market|Currency appreciation and depreciation|Net exports and capital flows|Trade barriers|Exchange rates and aggregate demand']
];
const physics1 = [
 ['Kinematics','Scalars and vectors in one dimension|Displacement, velocity, and acceleration|Representing motion|Reference frames and relative motion|Vectors and motion in two dimensions'],
 ['Force and Translational Dynamics','Systems and center of mass|Forces and free-body diagrams|Newton’s third law|Newton’s first law|Newton’s second law|Gravitational force|Kinetic and static friction|Spring forces|Resistive forces|Circular motion'],
 ['Work, Energy, and Power','Work|Work and energy|Conservation of energy|Power|Force and potential energy|Energy diagrams'],
 ['Linear Momentum','Momentum|Impulse|Conservation of momentum|Collisions|Center of mass and momentum'],
 ['Torque and Rotational Dynamics','Rotational kinematics|Torque|Rotational inertia|Rotational Newton’s second law|Rotational equilibrium'],
 ['Energy and Momentum of Rotating Systems','Rotational kinetic energy|Angular momentum|Conservation of angular momentum|Rolling motion'],
 ['Oscillations','Simple harmonic motion|Mass-spring systems|Pendulums|Energy in oscillating systems'],
 ['Fluids','Density|Pressure|Fluids at rest|Buoyancy|Fluid flow and continuity|Bernoulli’s equation']
];
const physicsCMech = [
 ['Kinematics','Scalars and vectors|Displacement, velocity, and acceleration|Representing motion|Reference frames and relative motion|Motion in two or three dimensions'],
 ['Force and Translational Dynamics','Systems and center of mass|Forces and free-body diagrams|Newton’s third law|Newton’s first law|Newton’s second law|Gravitational force|Kinetic and static friction|Spring forces|Resistive forces|Circular motion'],
 ['Work, Energy, and Power','Work|Work and kinetic energy|Potential energy|Conservation of energy|Power'],
 ['Linear Momentum','Momentum|Impulse|Conservation of linear momentum|Collisions|Center of mass'],
 ['Torque and Rotational Dynamics','Rotational kinematics|Torque|Rotational inertia|Rotational Newton’s second law|Rotational equilibrium'],
 ['Energy and Momentum of Rotating Systems','Rotational kinetic energy|Rolling motion|Angular momentum|Conservation of angular momentum'],
 ['Oscillations','Simple harmonic motion|Mass-spring systems|Pendulums|Energy in oscillating systems']
];
const csa = [
 ['Using Objects and Methods','Primitive types|Creating objects|Calling methods|String methods|Wrapper classes|Math class methods'],
 ['Selection and Iteration','Boolean expressions|if statements|Compound Boolean expressions|Equivalent Boolean expressions|Iteration|while loops|for loops|Nested iteration'],
 ['Class Creation','Defining classes|Constructors|Methods|Instance variables|Access and scope|Writing methods|Testing classes'],
 ['Data Collections','Arrays|Array traversal|Array algorithms|ArrayList methods|ArrayList traversals|Searching and sorting|2D arrays|Inheritance|Recursion']
];
const csp = [
 ['Creative Development','Collaborative development|Program design|User-centered design|Program documentation|Testing and debugging'],
 ['Data','Data collection|Data storage|Data cleaning|Data visualization|Big data|Data privacy'],
 ['Algorithms and Programming','Variables and assignments|Expressions|Sequencing|Selection|Iteration|Algorithms|Procedures|Lists|Abstraction|Program analysis'],
 ['Computer Systems and Networks','Computing systems|Hardware and software|Networks|Internet protocols|Cybersecurity|Fault tolerance'],
 ['Impact of Computing','Beneficial and harmful effects|Bias and equity|Intellectual property|Digital divide|Computing innovations and society']
];
function course(id, name, short, tint, units, skills, edition, source) {
 return { id, name, short, tint, format:['art2d','drawing','art3d'].includes(id)?'portfolio':'course', raceEnabled:!['psych','art2d','drawing','art3d','lang','lit','chinese','french','latin','spanish','arthistory','musictheory'].includes(id), framework: { edition, checked: FRAMEWORK_CHECKED, source }, skills, units: units.map(([title, topics], i) => ({ number: i + 1, title, examAssessed: !((id==='precalc'&&i===3)||(id==='csp'&&i===4)), review: 'draft', materials:{guide:'draft',cards:'draft',written:'draft'}, topics: topics.split('|').map((name,j) => ({ id: `${i+1}.${j+1}`, name, review: 'draft', familiesReviewed: false, requiredFamilies: [] })) })) };
}
export const courses = [
 course('calc','AP Calculus BC','Calculus BC','#48dcec',calculus,['Processes','Representations','Justification','Communication'],'AP Calculus AB/BC CED; 2026–27 clarifications','https://apcentral.collegeboard.org/courses/ap-calculus-bc'),
 course('calca','AP Calculus AB','Calculus AB','#60d7bd',calculus.slice(0,8),['Processes','Representations','Justification','Communication'],'AP Calculus AB/BC CED; 2026–27 clarifications','https://apcentral.collegeboard.org/courses/ap-calculus-ab'),
 course('chem','AP Chemistry','Chemistry','#bda0ff',chemistry,['Models','Mathematical routines','Data analysis','Experimental methods','Argumentation'],'AP Chemistry CED; current online edition checked December 2026','https://apcentral.collegeboard.org/courses/ap-chemistry'),
 course('bio','AP Biology','Biology','#8cdda9',biology,['Concept Explanation','Visual Representations','Questions and Methods','Representing/Describing Data','Statistical Tests/Data Analysis','Argumentation'],'AP Biology CED; effective Fall 2025','https://apcentral.collegeboard.org/courses/ap-biology'),
 course('precalc','AP Precalculus','Precalculus','#ffb375',precalculus,['Procedural and Symbolic Fluency','Multiple Representations','Communication and Reasoning'],'AP Precalculus CED; effective Fall 2026','https://apcentral.collegeboard.org/courses/ap-precalculus'),
 course('apworld','AP World History: Modern','World History','#f7b36c',worldHistory,['Developments and processes','Sourcing and situation','Claims and evidence','Contextualization','Making connections','Argumentation'],'AP World History: Modern CED; effective Fall 2026','https://apcentral.collegeboard.org/courses/ap-world-history'),
 course('apgov','AP U.S. Government and Politics','U.S. Government','#78b5f2',government,['Concept Application','SCOTUS Application','Data Analysis','Argumentation'],'AP U.S. Government and Politics CED; 2026–27 required foundational documents','https://apcentral.collegeboard.org/courses/ap-united-states-government-and-politics'),
 course('macro','AP Macroeconomics','Macroeconomics','#68d3cb',macro,['Principles and Models','Interpretation','Manipulation','Graphing and Visuals'],'AP Macroeconomics CED; effective Fall 2026','https://apcentral.collegeboard.org/courses/ap-macroeconomics'),
 course('physics1','AP Physics 1: Algebra-Based','Physics 1','#85c4f4',physics1,['Creating Representations','Mathematical Routines','Scientific Questioning and Argumentation'],'AP Physics 1 CED; revised framework for 2025–26','https://apcentral.collegeboard.org/courses/ap-physics-1'),
 course('physicscm','AP Physics C: Mechanics','Physics C: Mechanics','#90a8ff',physicsCMech,['Creating Representations','Mathematical Routines','Scientific Questioning and Argumentation'],'AP Physics C: Mechanics CED; revised framework for 2025–26','https://apcentral.collegeboard.org/courses/ap-physics-c-mechanics'),
 course('csa','AP Computer Science A','Computer Science A','#f3a2b7',csa,['Design Code','Develop Code','Analyze Code','Document Code and Computing Systems'],'AP Computer Science A CED; current framework','https://apcentral.collegeboard.org/courses/ap-computer-science-a'),
 course('csp','AP Computer Science Principles','Computer Science Principles','#f0cf81',csp,['Computational Thinking Practices'],'AP Computer Science Principles CED; effective Fall 2023; redesign announced for 2027–28','https://apcentral.collegeboard.org/courses/ap-computer-science-principles'),
 course('apush','AP US History','US History','#ffc979',history,['Developments and processes','Sourcing and situation','Claims and evidence','Contextualization','Making connections','Argumentation'],'AP US History CED; effective Fall 2026','https://apcentral.collegeboard.org/courses/ap-united-states-history'),
 course('stats','AP Statistics','Statistics','#f2b280',statisticsUnits,['Formulate Questions','Collect Data','Analyze Data','Interpret Results'],'AP Statistics CED; effective Fall 2026','https://apcentral.collegeboard.org/courses/ap-statistics'),
 course('apes','AP Environmental Science','Environmental Science','#95ce8a',environmentalUnits,['Concept Explanation','Visual Representations','Text Analysis','Scientific Experiments','Data Analysis','Mathematical Routines','Environmental Solutions'],'AP Environmental Science CED; 2026–27 clarifications','https://apcentral.collegeboard.org/courses/ap-environmental-science'),
 course('psych','AP Psychology','Psychology','#e8a1c6',psychologyUnits,['Concept Application','Research Methods and Design','Data Interpretation','Argumentation'],'AP Psychology CED; current framework','https://apcentral.collegeboard.org/courses/ap-psychology'),
 course('art2d','AP 2-D Art and Design','2-D Art and Design','#e6af8d',artDesignUnits.art2d,['Inquiry and Investigation','Making Through Practice, Experimentation, and Revision','Communication and Reflection'],'AP Art and Design CED; portfolio assessment','https://apcentral.collegeboard.org/courses/ap-2-d-art-and-design'),
 course('drawing','AP Drawing','Drawing','#c7b6ed',artDesignUnits.drawing,['Inquiry and Investigation','Making Through Practice, Experimentation, and Revision','Communication and Reflection'],'AP Art and Design CED; portfolio assessment','https://apcentral.collegeboard.org/courses/ap-drawing'),
 course('art3d','AP 3-D Art and Design','3-D Art and Design','#e8c485',artDesignUnits.art3d,['Inquiry and Investigation','Making Through Practice, Experimentation, and Revision','Communication and Reflection'],'AP Art and Design CED; portfolio assessment','https://apcentral.collegeboard.org/courses/ap-3-d-art-and-design'),
 course('lang','AP English Language and Composition','English Language','#d1a9ee',additionalUnits.lang,['Rhetorical Situation','Claims and Evidence','Reasoning and Organization','Style'],'AP English Language and Composition CED; teacher-selected unit themes','https://apcentral.collegeboard.org/courses/ap-english-language-and-composition'),
 course('lit','AP English Literature and Composition','English Literature','#e7adc6',additionalUnits.lit,['Character','Setting','Structure','Narration','Figurative Language','Argumentation'],'AP English Literature and Composition CED','https://apcentral.collegeboard.org/courses/ap-english-literature-and-composition'),
 course('chinese','AP Chinese Language and Culture','Chinese','#e4b68d',additionalUnits.chinese,['Interpretive Communication','Interpersonal Communication','Presentational Communication','Cultural Understanding'],'AP Chinese Language and Culture CED; effective Fall 2026','https://apcentral.collegeboard.org/courses/ap-chinese-language-and-culture'),
 course('french','AP French Language and Culture','French','#a7c8ec',additionalUnits.french,['Interpretive Communication','Interpersonal Communication','Presentational Communication','Cultural Understanding'],'AP French Language and Culture CED; effective Fall 2026','https://apcentral.collegeboard.org/courses/ap-french-language-and-culture'),
 course('latin','AP Latin','Latin','#d6c1a1',additionalUnits.latin,['Reading and Comprehending','Translating','Analyzing Texts','Contextualizing'],'AP Latin CED; Pliny and Vergil syllabus','https://apcentral.collegeboard.org/courses/ap-latin'),
 course('spanish','AP Spanish Language and Culture','Spanish','#eeae89',additionalUnits.spanish,['Interpretive Communication','Interpersonal Communication','Presentational Communication','Cultural Understanding'],'AP Spanish Language and Culture CED; effective Fall 2026','https://apcentral.collegeboard.org/courses/ap-spanish-language-and-culture'),
 course('arthistory','AP Art History','Art History','#c1b6e6',additionalUnits.arthistory,['Visual Analysis','Contextual Analysis','Comparison','Artistic Traditions'],'AP Art History CED; 10-unit sequence','https://apcentral.collegeboard.org/courses/ap-art-history'),
 course('musictheory','AP Music Theory','Music Theory','#afd9dc',additionalUnits.musictheory,['Pitch and Rhythm','Harmony','Melody','Form','Aural Analysis'],'AP Music Theory CED; effective Fall 2026','https://apcentral.collegeboard.org/courses/ap-music-theory')
];
export const getCourse = id => courses.find(c => c.id === id);
for(const c of courses)for(const u of c.units){
 const decision=editorial.units[`${c.id}:${u.number}`];
 if(decision){u.review=decision.review||u.review;u.materials={...u.materials,...decision.materials};}
 for(const t of u.topics){const d=editorial.topics[`${c.id}:${t.id}`];if(d){t.review=d.review||t.review;t.familiesReviewed=d.familiesReviewed===true;t.requiredFamilies=Array.isArray(d.requiredFamilies)?d.requiredFamilies:[];}}
}
