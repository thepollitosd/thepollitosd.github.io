// Course names are transcribed from Cathedral Catholic's 2026–27 curriculum
// listing. This authoring inventory is used to verify the local course catalog.
// The page says 26 AP courses but names 27 distinct courses.
export const schoolGuide = 'https://www.cathedralcatholic.org/academics-counseling/curriculum-programs';
export const schoolGuideYear = '2026–27';
export const listedCourses = [
 'AP English Language and Composition',
 'AP English Literature and Composition',
 'AP Precalculus',
 'AP Statistics',
 'AP Calculus AB',
 'AP Calculus BC',
 'AP Environmental Science',
 'AP Biology',
 'AP Chemistry',
 'AP Computer Science Principles',
 'AP Computer Science A',
 'AP Physics 1',
 'AP Physics C: Mechanics',
 'AP World History: Modern',
 'AP United States History',
 'AP United States Government and Politics',
 'AP Macroeconomics',
 'AP Psychology',
 'AP Chinese Language and Culture',
 'AP French Language and Culture',
 'AP Latin',
 'AP Spanish Language and Culture',
 'AP 2-D Art and Design',
 'AP Drawing',
 'AP 3-D Art and Design',
 'AP Art History',
 'AP Music Theory'
];
export const pendingCourses = [];
// The language themes and Statistics units reflect the 2026–27 AP revisions.
// AP English Language units are intentionally numbered: teachers choose their
// own texts and unit themes. Art and Design uses portfolio sections, not units.
export const frameworkSections = {
 lang: Array.from({length:9},(_,i)=>`Unit ${i+1}`),
 lit: ['Short Fiction I','Poetry I','Longer Fiction or Drama I','Short Fiction II','Poetry II','Longer Fiction or Drama II','Short Fiction III','Poetry III','Longer Fiction or Drama III'],
 stats: ['Exploring One-Variable Data and Collecting Data','Probability, Random Variables, and Probability Distributions','Inference for Categorical Data: Proportions','Inference for Quantitative Data: Means','Regression Analysis'],
 apes: ['The Living World: Ecosystems','The Living World: Biodiversity','Populations','Earth Systems and Resources','Land and Water Use','Energy Resources and Consumption','Atmospheric Pollution','Aquatic and Terrestrial Pollution','Global Change'],
 psych: ['Biological Bases of Behavior','Cognition','Development and Learning','Social Psychology and Personality','Mental and Physical Health'],
 chinese: ['Families and Communities','Language and Culture','Art and Creativity','Science and Technology','Contemporary Life','Global Contexts'],
 french: ['Families and Communities','Language and Culture','Art and Creativity','Science and Technology','Contemporary Life','Global Contexts'],
 spanish: ['Families and Communities','Language and Culture','Art and Creativity','Science and Technology','Contemporary Life','Global Contexts'],
 latin: ['Teacher’s Choice: Latin Prose','Pliny’s Letters: Eruption of Mt. Vesuvius','Pliny’s Letters: Ghosts, Trajan, Calpurnia, and Latin Prose','Latin Poetry and Aeneid Books 1–2','Aeneid Books 4, 6, 7, 11, and 12','Course Project and Latin Poetry'],
 art2d: ['Sustained Investigation','Selected Works'],
 drawing: ['Sustained Investigation','Selected Works'],
 art3d: ['Sustained Investigation','Selected Works'],
 arthistory: ['Global Prehistory','Ancient Mediterranean','Early Europe and Colonial Americas','Later Europe and Americas','Indigenous Americas','Africa','West and Central Asia','South, East, and Southeast Asia','The Pacific','Global Contemporary'],
 musictheory: ['Music Fundamentals I: Pitch, Major Scales, Rhythm, and Meter','Music Fundamentals II: Minor Scales, Melody, Timbre, and Texture','Music Fundamentals III: Triads and Seventh Chords','Harmony and Voice Leading I: Chord Function, Cadence, and Phrase','Harmony and Voice Leading II: Chord Progressions and Predominant Function','Harmony and Voice Leading III: Embellishments, Motives, and Melodic Devices','Harmony and Voice Leading IV: Secondary Function','Modes and Form']
};
