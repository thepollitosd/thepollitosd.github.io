/** Content is edited as JavaScript records; these declarations document the contract. */
export type CourseId = 'calc' | 'chem' | 'apush';
export type Review = 'draft' | 'reviewed';
export interface Topic { id: string; name: string; review: Review; familiesReviewed: boolean; requiredFamilies: string[] }
export interface Unit { number: number; title: string; review: Review; materials:{guide:Review;cards:Review;written:Review}; topics: Topic[] }
export interface Course { id: CourseId; name: string; short: string; tint: string; framework: {edition: string; checked: string; source: string}; skills: string[]; units: Unit[] }
export type Answer = ({type:'number';value:number;relativeTolerance?:number;absoluteTolerance?:number;sigFigs?:number} | {type:'expression';value:string;vars:string[]} | {type:'choice';value:string} | {type:'text';values:string[]}) & {partials?:{answer:Answer;points:number;feedback:string}[]};
export interface Question { id:string;version:number;courseId:CourseId;unit:number;topic:string;skill:string;review:Review;prompt:string;choices?:{id:string;label:string}[];answer:Answer;explanation:string;source?:{title:string;url:string;itemVerified:boolean};stimulus?:string;templateId?:string;seed?:string;input?:{type:string;hint:string} }
export interface Template { id:string;version:number;courseId:CourseId;unit:number;topic:string;skill:string;review:Review;name:string;constraints:string;build:(rng:()=>number)=>Pick<Question,'prompt'|'answer'|'explanation'|'input'> }
export interface Grade { correct:boolean;points:number;message:string }
export interface Progress { version:1;questions:Record<string,{attempts:number;correct:number;courseId:CourseId;unit:number;topic:string;skill:string;questionId:string;missed:boolean;streak:number;due:number}>;runs:{mode:string;courseId:CourseId;date:string;n:number;correct:number;depth:number;perfect:boolean;complete:boolean}[];cards:Record<string,boolean>;skin:string;imported:boolean;importedTotals:{correct:number;best:number;perfect:number;dailies:number};settings:{sound:boolean;reducedMotion:boolean} }
export type RoomMessage = {type:'start'} | {type:'answer';index:number;answer:string} | {type:'ping'};
