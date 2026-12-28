const {makeIndex}=require('./retrieval');const {SEED,STOP}=require('./data');const cases=require('../data/evaluation.json');const assert=require('node:assert/strict');
const query=makeIndex(SEED,STOP);let supported=0,rank1=0,unsupported=0,abstained=0;for(let e of cases){const r=query(e.question);if(e.expected){supported++;if(r[0]?.id===e.expected)rank1++;}else{unsupported++;if(r.length===0)abstained++;}}
console.log(JSON.stringify({supported,rank1,unsupported,abstained}));assert.equal(rank1,supported);assert.equal(abstained,unsupported);assert.equal(query('What is the voltage?').length,0)
