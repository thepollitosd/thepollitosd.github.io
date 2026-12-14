import { integer } from '../lib/random.js';

// Original practice built from common balanced reactions. Coefficients are
// stored separately so every calculation uses the same reviewed equation.
// Species use neutral molecular formulas; aqueous ion questions live elsewhere.
const R = (id, type, reactants, products, note) => ({id,type,reactants,products,note});
const S = (formula, coefficient=1) => ({formula,coefficient});
export const reactionBank = [
 R('ammonia','synthesis',[S('N2'),S('H2',3)],[S('NH3',2)],'Nitrogen and hydrogen combine to form ammonia.'),
 R('water','synthesis',[S('H2',2),S('O2')],[S('H2O',2)],'Hydrogen combines with oxygen to form water.'),
 R('magnesium-oxide','synthesis',[S('Mg',2),S('O2')],[S('MgO',2)],'Magnesium oxidizes to magnesium oxide.'),
 R('iron-oxide','synthesis',[S('Fe',4),S('O2',3)],[S('Fe2O3',2)],'Iron oxidizes to iron(III) oxide.'),
 R('methane','combustion',[S('CH4'),S('O2',2)],[S('CO2'),S('H2O',2)],'Complete combustion forms carbon dioxide and water.'),
 R('ethane','combustion',[S('C2H6',2),S('O2',7)],[S('CO2',4),S('H2O',6)],'Complete combustion forms carbon dioxide and water.'),
 R('propane','combustion',[S('C3H8'),S('O2',5)],[S('CO2',3),S('H2O',4)],'Complete combustion forms carbon dioxide and water.'),
 R('ethanol','combustion',[S('C2H6O'),S('O2',3)],[S('CO2',2),S('H2O',3)],'Complete combustion forms carbon dioxide and water.'),
 R('hydrochloric-neutralization','acid–base',[S('HCl'),S('NaOH')],[S('NaCl'),S('H2O')],'A strong acid and strong base neutralize in a 1:1 ratio.'),
 R('sulfuric-neutralization','acid–base',[S('H2SO4'),S('NaOH',2)],[S('Na2SO4'),S('H2O',2)],'Each sulfuric acid formula unit supplies two acidic protons.'),
 R('phosphoric-neutralization','acid–base',[S('H3PO4'),S('NaOH',3)],[S('Na3PO4'),S('H2O',3)],'Complete neutralization consumes three moles of hydroxide per mole of acid.'),
 R('silver-chloride','precipitation',[S('AgNO3'),S('NaCl')],[S('AgCl'),S('NaNO3')],'Silver chloride is the insoluble product.'),
 R('barium-sulfate','precipitation',[S('BaCl2'),S('Na2SO4')],[S('BaSO4'),S('NaCl',2)],'Barium sulfate is the insoluble product.'),
 R('lead-iodide','precipitation',[S('Pb(NO3)2'),S('KI',2)],[S('PbI2'),S('KNO3',2)],'Lead(II) iodide is the insoluble product.'),
 R('carbonate-acid','gas evolution',[S('CaCO3'),S('HCl',2)],[S('CaCl2'),S('CO2'),S('H2O')],'Carbonate reacts with acid to release carbon dioxide.'),
 R('bicarbonate-acid','gas evolution',[S('NaHCO3'),S('HCl')],[S('NaCl'),S('CO2'),S('H2O')],'Bicarbonate reacts with acid to release carbon dioxide.'),
 R('zinc-acid','redox',[S('Zn'),S('HCl',2)],[S('ZnCl2'),S('H2')],'Zinc is oxidized; hydrogen ions are reduced.'),
 R('aluminum-acid','redox',[S('Al',2),S('HCl',6)],[S('AlCl3',2),S('H2',3)],'Aluminum is oxidized; hydrogen ions are reduced.'),
 R('iron-copper','redox',[S('Fe'),S('CuSO4')],[S('FeSO4'),S('Cu')],'Iron displaces copper(II) from solution.'),
 R('chlorate','decomposition',[S('KClO3',2)],[S('KCl',2),S('O2',3)],'Potassium chlorate decomposes to potassium chloride and oxygen.'),
 R('peroxide','decomposition',[S('H2O2',2)],[S('H2O',2),S('O2')],'Hydrogen peroxide decomposes to water and oxygen.'),
 R('limestone','decomposition',[S('CaCO3')],[S('CaO'),S('CO2')],'Calcium carbonate decomposes to calcium oxide and carbon dioxide.')
];
export const equation = reaction => `${reaction.reactants.map(s=>`${s.coefficient===1?'':s.coefficient}${s.formula}`).join(' + ')} → ${reaction.products.map(s=>`${s.coefficient===1?'':s.coefficient}${s.formula}`).join(' + ')}`;

const numeric = (prompt,value,explanation) => ({prompt,answer:{type:'number',value,relativeTolerance:0.001},explanation,input:{type:'number',hint:'Enter a number in mol. A fraction or decimal is accepted.'}});
const atomicMass={H:1.008,C:12.011,N:14.007,O:15.999,Na:22.990,Mg:24.305,Al:26.982,P:30.974,S:32.06,Cl:35.45,K:39.098,Ca:40.078,Fe:55.845,Cu:63.546,Zn:65.38,Ag:107.868,I:126.904,Ba:137.327,Pb:207.2};
export const molarMass=formula=>Object.entries(atomCounts(formula)).reduce((mass,[element,count])=>{if(!(element in atomicMass))throw Error(`Missing atomic mass: ${element}`);return mass+atomicMass[element]*count;},0);
const choose = (random,items) => items[integer(random,0,items.length-1)];
export const reactionTemplates = reactionBank.flatMap(reaction => {
 const prefix=`chem-reaction-${reaction.id}`;
 const base={version:1,courseId:'chem',unit:4,topic:'4.5',skill:'Mathematical routines',review:'draft',constraints:'Balanced, neutral molecular equation; generated amounts are positive and finite.'};
 const stoich={...base,id:`${prefix}-mole-ratio`,name:`${reaction.id}: mole ratio`,build:random=>{
  const a=choose(random,reaction.reactants),p=choose(random,reaction.products),factor=integer(random,2,24)/2;
  const given=Number((factor*a.coefficient).toFixed(2)),answer=Number((factor*p.coefficient).toFixed(2));
  return numeric(`For ${equation(reaction)}, ${given.toFixed(2)} mol ${a.formula} reacts with all other reactants in excess. How many mol ${p.formula} can form?`,answer,`The balanced equation gives ${a.coefficient} mol ${a.formula} → ${p.coefficient} mol ${p.formula}. Multiply ${given.toFixed(2)} by ${p.coefficient}/${a.coefficient} to get ${answer.toFixed(2)} mol ${p.formula}. ${reaction.note}`);
 }};
 const yieldTemplate={...base,id:`${prefix}-percent-yield`,name:`${reaction.id}: percent yield`,build:random=>{
  const p=choose(random,reaction.products),theoretical=integer(random,4,20)*p.coefficient/2,percent=integer(random,50,95),actual=Number((theoretical*percent/100).toFixed(4));
  return {...numeric(`For ${equation(reaction)}, the theoretical yield of ${p.formula} is ${theoretical.toFixed(2)} mol, but ${actual.toFixed(4)} mol is collected. What is the percent yield?`,percent,`Percent yield = actual/theoretical × 100 = ${actual.toFixed(4)}/${theoretical.toFixed(2)} × 100 = ${percent}%. The balanced reaction determines theoretical yield; collection losses or side reactions may lower actual yield.`),input:{type:'number',hint:'Enter a percentage as a number, without the % sign.'}};
 }};
 const massTemplate={...base,id:`${prefix}-mass`,name:`${reaction.id}: mass stoichiometry`,build:random=>{
  const a=choose(random,reaction.reactants),p=choose(random,reaction.products),moles=integer(random,2,20)/10;
  const mass=Number((moles*molarMass(a.formula)).toFixed(3));
  const productMass=Number(((mass/molarMass(a.formula))*(p.coefficient/a.coefficient)*molarMass(p.formula)).toPrecision(3));
  return {...numeric(`For ${equation(reaction)}, ${mass.toFixed(3)} g ${a.formula} reacts with the other reactants in excess. What mass of ${p.formula} can form, in grams? Round to 3 significant figures.`,productMass,`Convert ${mass.toFixed(3)} g ${a.formula} to moles using ${molarMass(a.formula).toFixed(3)} g/mol. Multiply by the balanced ratio ${p.coefficient}/${a.coefficient}, then by ${molarMass(p.formula).toFixed(3)} g/mol for ${p.formula}. The theoretical mass is ${productMass} g.`),answer:{type:'number',value:productMass,relativeTolerance:0.005},input:{type:'number',hint:'Enter grams. Equivalent decimal and scientific notation are accepted.'}};
 }};
 const items=[stoich,yieldTemplate,massTemplate];
 if(reaction.reactants.length>1) items.push({...base,id:`${prefix}-limiting`,name:`${reaction.id}: limiting reactant`,build:random=>{
  const a=reaction.reactants[0],b=reaction.reactants[1],p=choose(random,reaction.products);
  const aFactor=integer(random,2,10),bFactor=integer(random,2,10)+(aFactor===5?1:0);
  const aMol=a.coefficient*aFactor,bMol=b.coefficient*bFactor,extent=Math.min(aFactor,bFactor),answer=p.coefficient*extent;
  return numeric(`For ${equation(reaction)}, start with ${aMol.toFixed(2)} mol ${a.formula} and ${bMol.toFixed(2)} mol ${b.formula}. What is the maximum mol ${p.formula}?`,answer,`Divide each amount by its coefficient: ${aMol}/${a.coefficient} = ${aFactor} reaction batches and ${bMol}/${b.coefficient} = ${bFactor} batches. The smaller value limits the reaction. ${extent} × ${p.coefficient} = ${answer} mol ${p.formula}.`);
 }});
 return items;
});

// Small formula parser for authoring validation; not part of the learner UI.
export function atomCounts(formula){
 const tokens=formula.match(/[A-Z][a-z]?|\d+|[()]/g)||[];let at=0;
 function group(){const counts={};while(at<tokens.length&&tokens[at]!==')'){
  if(tokens[at]==='('){at++;const inner=group();if(tokens[at++]!==')')throw Error(`Unclosed formula: ${formula}`);const factor=/^\d+$/.test(tokens[at]||'')?Number(tokens[at++]):1;for(const [el,n] of Object.entries(inner))counts[el]=(counts[el]||0)+n*factor;}
  else{const el=tokens[at++];if(!/^[A-Z][a-z]?$/.test(el))throw Error(`Bad formula: ${formula}`);const factor=/^\d+$/.test(tokens[at]||'')?Number(tokens[at++]):1;counts[el]=(counts[el]||0)+factor;}
 }return counts;}
 const result=group();if(at!==tokens.length||tokens.join('')!==formula)throw Error(`Bad formula: ${formula}`);return result;
}
export function balance(reaction){const side=terms=>terms.reduce((total,s)=>{for(const [element,count] of Object.entries(atomCounts(s.formula)))total[element]=(total[element]||0)+count*s.coefficient;return total;},{});return JSON.stringify(Object.entries(side(reaction.reactants)).sort())===JSON.stringify(Object.entries(side(reaction.products)).sort());}
