// Original AP Psychology study material for the 2025 framework.
export const psychologyUnits=[
 ['Biological Bases of Behavior','Neural communication|Brain structures|Sensation and sleep'],
 ['Cognition','Perception|Memory|Thinking and intelligence'],
 ['Development and Learning','Development|Classical and operant conditioning|Observational learning'],
 ['Social Psychology and Personality','Social influence|Attitudes and attribution|Personality'],
 ['Mental and Physical Health','Stress and health|Psychological disorders|Treatment']
];
export const psychologyGuides=[
 'Behavior and mental processes have biological foundations. Neurons communicate through electrical signals and neurotransmitters; brain regions contribute to specialized functions but work in networks. Describe how a biological process could affect a measured behavior without treating correlation as proof of cause.',
 'Cognition includes attention, perception, memory, language, and problem solving. Sensory input is organized through both stimulus features and expectations. Memory requires encoding, storage, and retrieval; retrieval cues and interference can change performance without erasing stored information.',
 'Development reflects interactions among biology, experience, and culture across the lifespan. Classical conditioning links stimuli, operant conditioning links behavior and consequences, and observational learning uses models. Identify the process from the evidence rather than from a label alone.',
 'People’s behavior changes with social context, group norms, and interpretations of others. Attribution errors can overemphasize personal traits while overlooking situations. Personality approaches describe stable patterns but should not turn a single behavior into a broad diagnosis.',
 'Stress responses affect physical and mental health. Psychological disorders are defined through patterns of symptoms and impairment, not everyday variations in mood. Treatments differ in mechanisms and evidence; ethical research and care require attention to culture, consent, and access.'
];
export const psychologyCards=[
 `What does a neurotransmitter do?|It carries a chemical signal across a synapse to a receiving cell.
Which brain structure is central to forming many new explicit memories?|The hippocampus.
Why is the endocrine system slower than a neural signal?|Hormones travel through the bloodstream and often have longer-lasting effects.
What is a circadian rhythm?|An approximately 24-hour biological cycle that helps regulate sleep and other functions.`,
 `What is top-down processing?|Using expectations and prior knowledge to interpret sensory information.
What is encoding?|Transforming information into a form that can be stored in memory.
What is retrieval?|Bringing stored information back into conscious use.
What is a heuristic?|A mental shortcut that can speed judgment but sometimes creates systematic errors.`,
 `What is classical conditioning?|Learning an association between stimuli so one comes to elicit a response.
What is operant conditioning?|Learning in which consequences affect the future frequency of a behavior.
What is observational learning?|Learning by watching others and the consequences of their actions.
What does longitudinal research follow?|The same participants across multiple time points.`,
 `What is the fundamental attribution error?|Overestimating dispositional causes and underestimating situational causes for others’ behavior.
What is conformity?|Adjusting behavior or judgment to align with a group.
What is cognitive dissonance?|Discomfort from inconsistent beliefs, attitudes, or actions that can motivate change.
What does a trait approach describe?|Relatively stable patterns in how people tend to think, feel, and act.`,
 `What is a stressor?|An event or condition that challenges a person’s coping resources.
Why does diagnosis require more than a common emotion?|Clinical assessment considers a pattern, duration, context, and impairment.
What is cognitive behavioral therapy?|A treatment that works on patterns of thought and behavior.
What is informed consent in research?|A participant’s voluntary agreement after learning relevant procedures, risks, and rights.`
];
const cases=[
 [
  ['A patient can recall childhood events but struggles to form new explicit memories after injury. Which structure is most directly implicated?','Hippocampus',['Cerebellum','Medulla','Occipital lobe'],'The hippocampus is important for consolidating many new explicit memories; this pattern does not imply all memories are stored in one place.'],
  ['A researcher changes room lighting and measures reaction time. What is the dependent variable?','Reaction time',['Room lighting','The research hypothesis','The participant’s consent'],'Reaction time is the measured outcome; lighting is the manipulated independent variable.']
 ],
 [
  ['A person recognizes a blurry word because the sentence makes one interpretation likely. Which process is illustrated?','Top-down processing',['Absolute threshold','Sensory adaptation','Habituation'],'Context and expectations guide interpretation of ambiguous sensory input.'],
  ['A student recalls a concept more easily when seeing the same diagram used while studying. What best explains the improvement?','A retrieval cue',['Retroactive interference','Encoding failure','A conditioned reflex'],'The diagram acts as a cue that helps access stored information.']
 ],
 [
  ['A tone is repeatedly paired with food. Later the tone alone elicits salivation. The tone is now what?','A conditioned stimulus',['An unconditioned response','A negative reinforcer','A punishment'],'After learning, the previously neutral tone elicits the conditioned response.'],
  ['A child watches a peer receive praise for helping and then imitates the behavior. Which learning process is illustrated?','Observational learning',['Classical conditioning','Habituation','Maturation alone'],'The child learns from a model and the observed consequence.']
 ],
 [
  ['Someone calls a classmate lazy for arriving late without considering a bus breakdown. Which bias is illustrated?','Fundamental attribution error',['Confirmation bias in memory','Sensory adaptation','Counterconditioning'],'The judgment overweights a trait and underweights a situational explanation.'],
  ['A student publicly agrees with a group answer they privately think is wrong. What concept best fits?','Conformity',['Classical conditioning','Retrieval failure','Circadian entrainment'],'The student changes an expressed judgment to align with group pressure.']
 ],
 [
  ['A researcher studies whether a counseling approach reduces symptoms. What comparison strengthens a causal claim?','Randomly assign participants to treatment and comparison conditions',['Ask only participants who feel better','Measure symptoms only after treatment','Remove informed consent'],'Random assignment makes preexisting differences less likely to explain the treatment contrast.'],
  ['A person feels anxious before one exam. Why is that alone insufficient to diagnose a disorder?','Diagnosis requires a broader pattern, context, and impairment',['Anxiety has no biological component','All disorders require medication','Only physical symptoms count'],'A single common emotion does not establish persistent clinically significant symptoms or impairment.']
 ]
];
export const psychologyQuestions=cases.flatMap((set,i)=>set.map(([prompt,correct,wrong,explanation],j)=>({id:`psych-u${i+1}-case-${j+1}`,version:1,courseId:'psych',unit:i+1,topic:`${i+1}.${j+1}`,skill:'Concept Application',review:'draft',prompt,choices:[correct,...wrong].map((label,k)=>({id:String(k),label})),answer:{type:'choice',value:'0'},explanation})));
