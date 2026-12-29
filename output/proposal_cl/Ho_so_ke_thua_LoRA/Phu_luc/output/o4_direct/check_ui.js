const fs=require('fs'),vm=require('vm'),assert=require('assert');
const src=fs.readFileSync('compare.html','utf8');
const ids=Object.fromEntries([...src.matchAll(/id="([a-z]+)"/g)].map(m=>[m[1],{addEventListener(type,fn){this[type]=fn}}]));
const context={document:{getElementById:k=>ids[k]}};
let count=0;
for (const metric of ['greedy','forced'])for(const view of ['delta','abs','invalid']){
 ids.metric.value=metric;ids.view.value=view;
 vm.runInNewContext(src.split('<script>')[1].split('</script>')[0],{...context});
 const cells=[...ids.matrix.innerHTML.matchAll(/data-t="([^"]+)" data-s="([^"]+)"/g)];
 assert.equal(cells.length,105);
 assert.equal((ids.matrix.innerHTML.match(/cell selected/g)||[]).length,14);
 for(const [,t,s] of cells){
  ids.matrix.click({target:{closest(){return {dataset:{t,s}}}}});
  assert(!/undefined|NaN|Infinity/.test(JSON.stringify(ids)));
  count++;
 }
}
console.log('Checked',count,'matrix selections');
