// AP Statistics framework revised for 2026–27. Original practice items.
export const statisticsUnits = [
 ['Exploring One-Variable Data and Collecting Data','Distributions|Numerical summaries|Sampling and study design'],
 ['Probability, Random Variables, and Probability Distributions','Probability rules|Discrete random variables|Binomial distributions'],
 ['Inference for Categorical Data: Proportions','Sampling distributions|One-proportion inference|Two-proportion inference'],
 ['Inference for Quantitative Data: Means','Sampling distributions of means|One-sample t inference|Two-sample t inference'],
 ['Regression Analysis','Scatterplots and correlation|Least-squares regression|Inference for slope']
];
export const statisticsGuides = [
 'Describe a distribution using shape, center, spread, and unusual values. Match numerical summaries to the data shape: a median and IQR resist outliers better than a mean and standard deviation. Random sampling supports generalization to a population; random assignment supports a causal comparison.',
 'Use probability rules only after defining events. For independent trials with a fixed success probability, a binomial variable counts successes in a fixed number of trials. Its mean is np and its standard deviation is the square root of np(1−p). Check the binomial conditions before using the model.',
 'A sample proportion estimates a population proportion. For a confidence interval, check random sampling or assignment, independence, and large-count conditions. Interpret confidence as the long-run success rate of the method, not as a probability that a fixed parameter moves.',
 'The t model accounts for estimating population spread from a sample. Check how observations were collected, independence, and whether a normal approximation is reasonable. State the parameter, use the proper t procedure, and interpret the result in context.',
 'A scatterplot reveals direction, form, strength, and unusual points. The least-squares line predicts a response from an explanatory variable; its slope describes predicted response change per input unit. Residuals reveal model failures. Association alone does not establish causation.'
];
export const statisticsCards = [
 `Which summaries resist outliers better?|The median and IQR, because extreme observations have less influence on them.
What does random sampling support?|Generalizing a result from the sample to its population, when the sampling process is valid.
What does random assignment support?|A causal comparison of treatments by balancing other variables on average.
How should a distribution be described?|Report shape, center, spread, and unusual observations in context.`,
 `When is a count binomial?|A fixed number of independent trials, two outcomes per trial, and a constant success probability.
What is the mean of Bin(n,p)?|np.
What is the standard deviation of Bin(n,p)?|The square root of np(1−p).
What is the complement rule?|P(not A) = 1 − P(A).`,
 `What parameter does a sample proportion estimate?|The population proportion p.
What does a 95% confidence level mean?|In repeated sampling, about 95% of intervals made by the method capture the fixed parameter.
What does a small p-value indicate?|Data at least as extreme as observed would be unusual if the null model were true.
Why check large counts for a proportion z method?|The normal approximation to the sampling distribution must be reasonable.`,
 `Why use a t distribution for a mean?|The population standard deviation is unknown and estimated from the sample.
What parameter does a one-sample t interval estimate?|The population mean of the measured quantitative variable.
What does a wider confidence interval reflect?|Less precision about the parameter under the stated procedure.
Why examine skew and outliers for a small sample?|They can make the t approximation unreliable.`,
 `What does a regression slope describe?|The change in predicted response per one-unit increase in the explanatory variable.
What is a residual?|Observed response minus predicted response.
What does a curved residual pattern suggest?|A straight-line model may miss systematic structure.
Does correlation establish causation?|No. Confounding or reverse direction may explain an association.`
];
const item=(id,unit,topic,name,build)=>({id:`stats-${id}`,version:1,courseId:'stats',unit,topic,skill:'Analyze Data',name,review:'draft',build});
const number=(prompt,value,explanation)=>({prompt,answer:{type:'number',value,relativeTolerance:1e-6},input:{type:'number',hint:'Enter a numerical value.'},explanation});
const n=(r,low,high)=>low+Math.floor(r()*(high-low+1));
export const statisticsTemplates = [
 item('mean',1,'1.2','Mean of a data set',r=>{const a=n(r,2,8),b=n(r,2,8),c=n(r,2,8),d=n(r,2,8);return number(`Find the mean of the observations ${a}, ${b}, ${c}, and ${d}.`,(a+b+c+d)/4,`Add the four values and divide by 4: (${a}+${b}+${c}+${d})/4 = ${(a+b+c+d)/4}.`);}),
 item('sample-proportion',1,'1.3','Sample proportion',r=>{const sample=n(r,4,10)*10,yes=n(r,2,8)*5;return number(`A random sample of ${sample} students includes ${yes} who use a study app. Find the sample proportion who use it.`,yes/sample,`The sample proportion is the count in the category divided by sample size: ${yes}/${sample} = ${yes/sample}. Random sampling matters for generalization.`);}),
 item('complement',2,'2.1','Complement probability',r=>{const p=n(r,1,8)/10;return number(`An event has probability ${p.toFixed(1)}. Find the probability it does not occur.`,1-p,`A and its complement exhaust all possibilities, so P(not A)=1−${p.toFixed(1)}=${(1-p).toFixed(1)}.`);}),
 item('binomial-mean',2,'2.3','Binomial mean',r=>{const trials=n(r,4,12),p=n(r,1,8)/10;return number(`A binomial variable counts successes in ${trials} independent trials with success probability ${p.toFixed(1)}. Find its mean.`,trials*p,`For Bin(n,p), the mean is np = ${trials}(${p.toFixed(1)}) = ${trials*p}.`);}),
 item('proportion-se',3,'3.1','Standard error of a proportion',r=>{const sample=n(r,4,12)*10,p=n(r,2,8)/10,v=Math.sqrt(p*(1-p)/sample);return number(`A sample proportion is ${p.toFixed(1)} from n = ${sample}. Estimate its standard error.`,v,`Use √[p̂(1−p̂)/n] = √[${p.toFixed(1)}(1−${p.toFixed(1)})/${sample}] ≈ ${v.toFixed(4)}. Check the conditions before applying normal inference.`);}),
 item('proportion-z',3,'3.2','One-proportion z statistic',r=>{const sample=100,p0=n(r,2,7)/10,observed=p0+n(r,1,2)/10,z=(observed-p0)/Math.sqrt(p0*(1-p0)/sample);return number(`Test H₀: p = ${p0.toFixed(1)} with n = 100 and p̂ = ${observed.toFixed(1)}. Find the one-proportion z statistic.`,z,`Use (p̂−p₀)/√[p₀(1−p₀)/n] = (${observed.toFixed(1)}−${p0.toFixed(1)})/√[${p0.toFixed(1)}(1−${p0.toFixed(1)})/100] ≈ ${z.toFixed(3)}.`);}),
 item('t-statistic',4,'4.2','One-sample t statistic',r=>{const mean=n(r,20,40),nullMean=mean-n(r,2,5),s=n(r,4,10),sample=n(r,4,9)**2,t=(mean-nullMean)/(s/Math.sqrt(sample));return number(`A sample of n = ${sample} has mean ${mean} and sample SD ${s}. For H₀: μ = ${nullMean}, find the t statistic.`,t,`Use (x̄−μ₀)/(s/√n) = (${mean}−${nullMean})/(${s}/√${sample}) = ${t.toFixed(3)}.`);}),
 item('mean-se',4,'4.1','Standard error of a mean',r=>{const s=n(r,3,12),sample=n(r,3,10)**2;return number(`A sample of n = ${sample} observations has sample SD ${s}. Find the estimated standard error of its mean.`,s/Math.sqrt(sample),`The estimated standard error is s/√n = ${s}/√${sample} = ${s/Math.sqrt(sample)}.`);}),
 item('regression-prediction',5,'5.2','Regression prediction',r=>{const intercept=n(r,1,9),slope=n(r,2,8),x=n(r,2,8);return number(`A least-squares line is ŷ = ${intercept} + ${slope}x. Predict y when x = ${x}.`,intercept+slope*x,`Substitute x = ${x}: ŷ = ${intercept} + ${slope}(${x}) = ${intercept+slope*x}. Prediction outside the observed x range may be unreliable.`);}),
 item('residual',5,'5.2','Regression residual',r=>{const predicted=n(r,10,30),observed=predicted+n(r,-5,5);return number(`A regression model predicts ${predicted}, but the observed response is ${observed}. Find the residual.`,observed-predicted,`Residual = observed − predicted = ${observed} − ${predicted} = ${observed-predicted}. Its sign shows whether the model under- or overpredicted.`);})
];
