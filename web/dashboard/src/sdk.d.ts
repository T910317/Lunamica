export interface Config {
  id?: number
  name: string
  m: number
  ctx: '8K'|'32K'|'64K'|'128K'|'192K'
  limit: number
  mode: 'GPU'|'GPU + ANE'
}
export interface Slot extends Config {
  id: number
  active: number
  queued: number
  live: boolean
  estimateGB: number
}
export interface AneSample {
  scope:'host'
  source:'simulated'|'unavailable'
  endMs:number
  windowMs:number
  busyMs:number|null
  percent:number|null
}
export interface State {
  simulation: true
  version: 1
  capacity: 128|16
  auto: boolean
  slots: Slot[]
  models: [name:string,precision:string,weightGB:number,rows:number,experts:number][]
  metrics: {ane?:AneSample,prefill:number,decode:number,usedGB:number,hitPercent:number}
  events: {time:string,level:'INFO'|'WARN'|'ERROR',src:string,msg:string}[]
  diagnostics: {ane?:AneSample,simulation:true,at:string,node:string,usedGB:number,slots:Omit<Slot,'name'>[],checks:[string,boolean,string][]}
}
export interface Frame {
  id:number
  kind:'moe'|'dense'
  at:number
  phase:number
  layers:number[][]
}
export interface Commands {
  save: Config
  remove: {id:number}
  load: {id:number}
  unload: {id:number}
  send: {id:number}
  traffic: {enabled:boolean}
  reset: {capacity:128|16}
}
export interface Client {
  state():Promise<State>
  estimate(config:Config):Promise<{cost:number,available:number}>
  activity(id:number):Promise<Frame>
  command<K extends keyof Commands>(action:K,args:Commands[K]):Promise<State & {selected?:number,problem?:'MEMORY_BUDGET'}>
}
export type Transport=(method:'state'|'estimate'|'activity'|'command',data:object)=>Promise<unknown>
export function createLunamica(transport:Transport):Client
export function httpTransport(base?:string,request?:typeof fetch):Transport
