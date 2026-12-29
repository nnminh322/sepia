const fs=require('fs'),vm=require('vm'),assert=require('assert');
const src=fs.readFileSync('compare.html','utf8');
const ids=Object.fromEntries([...src.matchAll(/id="([a-z]+)"/g)].map(m=>[m[1],{addEventListener(){}}]));
ids.contrast.options=[{},{},{}];
const sandbox={document:{getElementById:id=>ids[id]}};
let cases=0;
for(const split of ['new','shuffle','pooled','confirm','original']){
 for(const contrast of ['yelp-base','yelp-none','base-none']){
  for(const metric of ['em_pp','forced_pp','nll']){
   Object.assign(ids.split,{value:split});Object.assign(ids.contrast,{value:contrast});Object.assign(ids.metric,{value:metric});
   vm.runInNewContext(src.split('<script>')[1].split('</script>')[0],{...sandbox});
   assert.equal(ids.rows.innerHTML.split('<tr>').length-1,['new','shuffle'].includes(split)?15:5);
   assert.equal(ids.chart.innerHTML.split('class="line"').length-1,5);
   assert(!/undefined|NaN|Infinity/.test(JSON.stringify(ids)));
   assert.equal(ids.bottom.hidden,!['new','shuffle'].includes(split));
   cases++;
  }
 }
}
console.log('UI checks',cases);
