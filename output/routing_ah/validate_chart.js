const fs=require('fs'),vm=require('vm');
const src=fs.readFileSync('compare.html','utf8').split('<script>')[1].split('</script>')[0];
const dom={};
const document={getElementById(id){return dom[id]??={value:({ds:'few',metric:5,seed:-1,stream:-1})[id]}}};
vm.runInNewContext(src+`
for(const d of ['bank','clinc','few']){
 el('ds').value=d;setRuns();
 for (let r=-1;r<=(d==='clinc'?5:4);r++) for(let seed of [-1,7,27,47]) for(let m of [5,6,7,8]){
   el('stream').value=r;el('seed').value=seed;el('metric').value=m;draw();
   if(!el('chart').innerHTML.includes('polyline')||!el('tab').innerHTML.includes('Mean + OAS')|| /NaN|undefined/.test(el('chart').innerHTML+el('tab').innerHTML))throw Error([d,r,seed,m]);
 }
 toggle('A');toggle('A');el('stream').value=-1
}`,{document});
console.log('304 chart configurations passed')
