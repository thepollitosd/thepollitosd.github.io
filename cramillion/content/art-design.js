// AP Art and Design is portfolio-assessed: these are original preparation
// questions and self-review materials, never automatic portfolio scores.
export const artDesignUnits={
 art2d:[['Sustained Investigation','Inquiry question|2-D composition|Revision and documentation'],['Selected Works','2-D design principles|Selection|Written evidence']],
 drawing:[['Sustained Investigation','Inquiry question|Mark making and form|Revision and documentation'],['Selected Works','Drawing skills|Selection|Written evidence']],
 art3d:[['Sustained Investigation','Inquiry question|3-D form and space|Revision and documentation'],['Selected Works','3-D design principles|Selection|Written evidence']]
};
const medium={
 art2d:{name:'2-D Art and Design',focus:'composition, visual hierarchy, and interaction of forms on a two-dimensional surface',evidence:'cropping and contrast'},
 drawing:{name:'Drawing',focus:'line, mark making, light, and the illusion of form',evidence:'contour and value'},
 art3d:{name:'3-D Art and Design',focus:'form, volume, space, and viewer movement',evidence:'scale and material joins'}
};
export const artDesignGuides=Object.fromEntries(Object.entries(medium).map(([id,m])=>[id,[
 `A sustained investigation begins with a question that can evolve through making. Develop related works, test materials and processes, document revisions, and explain what each decision revealed. In ${m.name}, attend to ${m.focus}. Strong evidence shows development across works rather than repeating one finished image.`,
 `Selected Works asks for a deliberate choice of finished works that show skill and thoughtful making. Evaluate each work on its own and in relation to the group. For ${m.name}, discuss ${m.focus}; use specific visual evidence, such as ${m.evidence}, to connect a decision to its effect.`
 ]]));
export const artDesignCards=Object.fromEntries(Object.entries(medium).map(([id,m])=>[id,[
 `What makes a sustained investigation more than a theme?|It develops a specific inquiry through connected works, decisions, experiments, and revisions.
What should process documentation show?|How materials, methods, and ideas changed as the inquiry developed.
How can a written explanation support portfolio evidence?|Name a specific decision, why it was made, and how it changed the work.
Which ${m.name} focus belongs in a critique?|${m.focus}.`,
 `What is the purpose of Selected Works?|Present finished works that demonstrate the maker’s skills and choices.
How should a work be selected?|Use specific evidence of effective making and communication, not only personal attachment.
Why should a statement cite visible details?|It lets a viewer connect an artistic claim to what is actually present.
What ${m.name} evidence can support analysis?|${m.evidence} can show how a choice shapes the viewer’s experience.`
 ]]));
export const artDesignWritten=(course,unit)=>({
 id:`${course.id}-u${unit.number}-written`,review:unit.materials.written,
 prompt:unit.number===1?`Describe an inquiry for a ${medium[course.id].name} sustained investigation. Explain two different experiments, what you would document, and how the second work would respond to the first.`:`Choose two ${medium[course.id].name} works for a Selected Works submission. Explain what each demonstrates using specific visible evidence, including ${medium[course.id].evidence} where relevant.`,
 rubric:unit.number===1?['State a focused, investigable artistic question.','Describe two distinct material or process experiments.','Explain how evidence from one work informs revision.','Connect visual choices to the inquiry.']:['Explain why each selected work belongs in the group.','Identify specific visual or material evidence.','Explain how a design choice affects meaning or viewer experience.','Use precise terms without claiming an official AP score.'],
 sample:unit.number===1?`An investigation of how familiar spaces feel altered at night could compare ${medium[course.id].evidence} across two related works. The first tests one approach; a photographed or sketched process record identifies what succeeds. The second deliberately revises that choice and explains the resulting change in the viewer’s reading.`:`Select works that demonstrate distinct strengths in ${medium[course.id].focus}. For each, identify a concrete visible decision, explain its effect, and show how the pair presents a coherent but varied body of work.`
});
export const artDesignQuestions=Object.entries(medium).flatMap(([id,m])=>[
 {unit:1,topic:'1.2',prompt:`An artist working in ${m.name} makes three nearly identical works and calls them a sustained investigation. What revision would best strengthen the investigation?`,correct:'Test a new material or visual approach in response to a specific question raised by the earlier work.',wrong:['Submit the same image at three sizes.','Change only the title of each work.','Avoid documenting decisions so viewers interpret freely.'],explanation:'A sustained investigation shows an inquiry developing through choices, experiments, and revision; repetition alone does not demonstrate investigation.'},
 {unit:1,topic:'1.3',prompt:`Which process note would best explain development in a ${m.name} investigation?`,correct:`I tested ${m.evidence}, saw that it changed the viewer’s focus, and revised the next work to make that effect clearer.`,wrong:['I made several works and liked the last one.','The process was creative and unique.','I used materials that were available.'],explanation:'Specific evidence links an experiment to a decision and a later revision, allowing the viewer to see the inquiry evolve.'},
 {unit:1,topic:'1.1',prompt:`Which question is most useful for a sustained investigation in ${m.name}?`,correct:`How can changes in ${m.evidence} alter the viewer’s understanding of a familiar place?`,wrong:['Is art important?','Can I make a good portfolio?','What is the best color?'],explanation:'A focused question suggests work that can be tested and revised; a broad preference question does not guide investigation.'},
 {unit:2,topic:'2.1',prompt:`A student selects a ${m.name} work because it was the first one made. Which reason better supports its inclusion?`,correct:`Its use of ${m.evidence} communicates the intended idea with clear visual evidence.`,wrong:['It took the longest time.','It was made before all the other works.','A friend said it was interesting.'],explanation:'Selected Works should be justified with evidence of making and communication visible in the work.'},
 {unit:2,topic:'2.2',prompt:`Which pair of ${m.name} works would make a stronger Selected Works submission?`,correct:'Two finished works that show distinct but well-explained strengths in making and communication.',wrong:['Two nearly identical works with no reason for the repetition.','One finished work and an unrelated rough sketch.','Two works chosen solely because they share a color.'],explanation:'A deliberate selection highlights skill and communication across the group while explaining each work’s contribution.'},
 {unit:2,topic:'2.3',prompt:`Which statement best supports a ${m.name} Selected Work?`,correct:`The change in ${m.evidence} directs attention to the central form and reinforces the work’s meaning.`,wrong:['This is my best work because I like it.','It is obvious what the viewer should feel.','The work will receive a high score.'],explanation:'A useful statement identifies visible evidence and explains how a choice shapes the viewer’s experience.'}
].map((record,index)=>({id:`${id}-u${record.unit}-case-${index+1}`,version:1,courseId:id,unit:record.unit,topic:record.topic,skill:'Communication and Reflection',review:'draft',prompt:record.prompt,choices:[record.correct,...record.wrong].map((label,i)=>({id:String(i),label})),answer:{type:'choice',value:'0'},explanation:record.explanation})));
