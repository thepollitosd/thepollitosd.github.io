// Your editorial decisions live here, outside compiled content.
// Add overrides only after checking the actual topic/family/material or question.
// Example unit: 'calc:1': {review:'reviewed',materials:{guide:'reviewed',cards:'reviewed',written:'reviewed'}}
// Example topic: 'calc:1.5': {review:'reviewed',familiesReviewed:true,requiredFamilies:['calc-polynomial-limit']}
// Example item: 'apush-u1-fact01-context': {review:'reviewed',version:1,source:{url:'https://…',title:'Specific reference',itemVerified:true}}
export const editorial = { units:{}, topics:{}, items:{} };
export function reviewItem(item){
 const decision=editorial.items[item.id];
 if(!decision||decision.version!==item.version)return item;
 return {...item,review:decision.review||item.review,...(decision.source?{source:{...item.source,...decision.source}}:{})};
}
