#!/bin/bash
# Starts what is not running and not done yet. Call it again at any time to see how far everything is.
#   student.sh    trains the small model on the LLM's answers and tests it
#   everyone.sh   lets it read the annual reports of every US company
#   alpha.sh      tests whether hidden links and changes in the reports earn money
#   risk.sh       tests whether the map knows who is in danger, and saves the map for the public page
cd "$(dirname "$0")" || exit 1
[ -n "$SEC_CONTACT" ] || { echo "Start it like this:  SEC_CONTACT=your@email bash start.sh"; exit 1; }
finished() {  # a result of the first version of alpha.py, which did not know the wave yet, does not count
  [ -f "$1.md" ] && grep -q "^=== .*DONE" "$1.log" 2>/dev/null && { [ "$1" != alpha ] || grep -q "The wave" alpha.md; }
}
for s in student everyone alpha risk; do
  if finished $s; then echo "$s: done, see $s.md"
  elif pgrep -f "bash $s.sh" > /dev/null; then echo "$s: running"
  else
    [ $s = alpha ] && [ -f alpha.md ] && [ ! -e alpha_first.md ] && cp alpha.md alpha_first.md
    echo "$s: starts now"; nohup bash $s.sh >> $s.log 2>&1 < /dev/null &
  fi
done
sleep "${SHOW:-8}"
for s in student everyone alpha risk; do echo; echo "--- $s.log"; grep -v '^$' $s.log | tail -n 2 | cut -c1-200; done
