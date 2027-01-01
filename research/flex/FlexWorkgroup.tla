------------------------------ MODULE FlexWorkgroup ------------------------------
(* Reduced model of the GPU workgroup-per-line kernel: 2 lanes, 2 items, 4 event
   slots, 3 bitonic sort stages, 2 block slots per lane. The barrier constants
   switch each synchronization point of the implementation's phase pipeline. *)
EXTENDS Flex, Sequences
CONSTANTS WaitForInit, WaitForEvents, WaitForReduce, WaitForSort,
          WaitForDeltaTotals, WaitForDeltaValues, WaitForAreaTotals,
          WaitForAreaValues, WaitForBest

ASSUME N = 2

Lanes == 0..1
Slots == 0..3
ValuesPerLane == 2
INF == 100000000
AllLanesDoneAt(pc, stage) == \A l \in Lanes : pc[l] >= stage
MaxInt(a, b) == IF a > b THEN a ELSE b

VARIABLES in, pc, positions, deltas, prefix_delta, prefix_count, prefix_area,
          lane_totals, lane_count_totals, lane_values, lane_count_values,
          reduce_total, reduce_slope, reduce_count, event_counter, best_index,
          lane_initial_total, lane_initial_slope, lane_initial_count,
          lane_event_len, outputs
vars == <<in, pc, positions, deltas, prefix_delta, prefix_count, prefix_area,
           lane_totals, lane_count_totals, lane_values, lane_count_values,
           reduce_total, reduce_slope, reduce_count, event_counter, best_index,
           lane_initial_total, lane_initial_slope, lane_initial_count,
           lane_event_len, outputs>>

LaneSlots(lane) == {lane, lane + 2}
BlockBase(lane) == lane * ValuesPerLane
CountDelta(v) == IF v > 0 THEN 1 ELSE IF v < 0 THEN -1 ELSE 0

ItemEventSeq(x, i) ==
  LET it == x.item[i] IN
  IF it.b < it.lo /\ it.b < it.hi
  THEN << [pos |-> (it.lo - it.b) \div it.f, delta |-> it.f],
          [pos |-> (it.hi - it.b) \div it.f, delta |-> -it.f] >>
  ELSE IF it.b < it.lo
       THEN << [pos |-> (it.lo - it.b) \div it.f, delta |-> it.f] >>
       ELSE IF it.b < it.hi
            THEN << [pos |-> (it.hi - it.b) \div it.f, delta |-> -it.f] >>
            ELSE <<>>

WriteEventPositions(arr, start, evs) ==
  IF Len(evs) = 0 THEN arr
  ELSE IF Len(evs) = 1 THEN [arr EXCEPT ![start] = evs[1].pos]
  ELSE [arr EXCEPT ![start] = evs[1].pos, ![start + 1] = evs[2].pos]

WriteEventDeltas(arr, start, evs) ==
  IF Len(evs) = 0 THEN arr
  ELSE IF Len(evs) = 1 THEN [arr EXCEPT ![start] = evs[1].delta]
  ELSE [arr EXCEPT ![start] = evs[1].delta, ![start + 1] = evs[2].delta]

StageK(stage) == IF stage = 0 THEN 2 ELSE 4
StageJ(stage) == IF stage = 0 THEN 1 ELSE IF stage = 1 THEN 2 ELSE 1
Other(index, j) ==
  CASE j = 1 -> IF index = 0 THEN 1 ELSE IF index = 1 THEN 0 ELSE IF index = 2 THEN 3 ELSE 2
    [] j = 2 -> IF index < 2 THEN index + 2 ELSE index - 2

RECURSIVE ApplySortRange(_, _, _, _, _)
ApplySortRange(stage, lane, index, pos, del) ==
  IF index >= 4 THEN <<pos, del>>
  ELSE IF index \in LaneSlots(lane) /\ Other(index, StageJ(stage)) > index
       THEN LET other == Other(index, StageJ(stage))
                a == pos[index]
                b == pos[other]
                ascending == index < StageK(stage)
                shouldSwap == IF ascending THEN a > b ELSE a < b
                pos2 == IF shouldSwap THEN [pos EXCEPT ![index] = b, ![other] = a] ELSE pos
                del2 == IF shouldSwap THEN [del EXCEPT ![index] = del[other], ![other] = del[index]] ELSE del
            IN ApplySortRange(stage, lane, index + 1, pos2, del2)
       ELSE ApplySortRange(stage, lane, index + 1, pos, del)

LocalPrefix(arr, base) ==
  [v \in 0..(ValuesPerLane - 1) |->
    IF v = 0 THEN arr[base] ELSE arr[base] + arr[base + 1]]

LocalCountPrefix(arr, base) ==
  [v \in 0..(ValuesPerLane - 1) |->
    IF v = 0 THEN CountDelta(arr[base])
    ELSE CountDelta(arr[base]) + CountDelta(arr[base + 1])]

WritePrefix(arr, base, vals, offset) ==
  [arr EXCEPT ![base] = vals[0] + offset, ![base + 1] = vals[1] + offset]

OffsetFor(totals, lane) == IF lane = 0 THEN 0 ELSE totals[0]

AreaContribution(index, event_len, pos, deltas_prefix, initial_slope) ==
  IF index < event_len
  THEN LET previous_position == IF index = 0 THEN 0 ELSE pos[index - 1]
           previous_prefix == IF index = 0 THEN 0 ELSE deltas_prefix[index - 1]
       IN (initial_slope + previous_prefix) * (pos[index] - previous_position)
  ELSE 0

AreaLocal(base, event_len, pos, deltas_prefix, initial_slope) ==
  LET c0 == AreaContribution(base, event_len, pos, deltas_prefix, initial_slope)
      c1 == AreaContribution(base + 1, event_len, pos, deltas_prefix, initial_slope)
  IN << [v \in 0..(ValuesPerLane - 1) |-> IF v = 0 THEN c0 ELSE c0 + c1], c0 + c1 >>

BestCandidate(lane, index) ==
  IF index < lane_event_len[lane] /\
     lane_initial_total[lane] + prefix_area[index] <= in.w
  THEN index + 1
  ELSE 0

LambdaFor(lane) ==
  IF best_index = 0
  THEN IF lane_initial_count[lane] > 0 /\ lane_initial_slope[lane] > 0
       THEN (in.w - lane_initial_total[lane]) \div lane_initial_slope[lane]
       ELSE 0
  ELSE LET k == best_index - 1
           selected == positions[k]
           selectedTotal == lane_initial_total[lane] + prefix_area[k]
           selectedSlope == lane_initial_slope[lane] + prefix_delta[k]
           selectedCount == lane_initial_count[lane] + prefix_count[k]
       IN IF selectedCount > 0 /\ selectedSlope > 0
          THEN selected + (in.w - selectedTotal) \div selectedSlope
          ELSE selected

InitStep(lane) ==
  /\ pc[lane] = 0
  /\ positions' = [positions EXCEPT ![lane] = INF, ![lane + 2] = INF]
  /\ deltas' = [deltas EXCEPT ![lane] = 0, ![lane + 2] = 0]
  /\ IF lane = 0
     THEN /\ event_counter' = 0 /\ best_index' = 0
     ELSE /\ UNCHANGED <<event_counter, best_index>>
  /\ pc' = [pc EXCEPT ![lane] = 1]
  /\ UNCHANGED <<in, prefix_delta, prefix_count, prefix_area, lane_totals,
                 lane_count_totals, lane_values, lane_count_values, reduce_total,
                 reduce_slope, reduce_count, lane_initial_total,
                 lane_initial_slope, lane_initial_count, lane_event_len, outputs>>

GenerateStep(lane) ==
  /\ pc[lane] = 1
  /\ WaitForInit => AllLanesDoneAt(pc, 1)
  /\ LET item == lane + 1
         it == in.item[item]
         evs == ItemEventSeq(in, item)
         start == event_counter
     IN /\ positions' = WriteEventPositions(positions, start, evs)
        /\ deltas' = WriteEventDeltas(deltas, start, evs)
        /\ event_counter' = start + Len(evs)
        /\ reduce_total' = [reduce_total EXCEPT ![lane] = Clamp(it.b, it)]
        /\ reduce_slope' = [reduce_slope EXCEPT
             ![lane] = IF it.b >= it.lo /\ it.b < it.hi THEN it.f ELSE 0]
        /\ reduce_count' = [reduce_count EXCEPT
             ![lane] = IF it.b >= it.lo /\ it.b < it.hi THEN 1 ELSE 0]
  /\ pc' = [pc EXCEPT ![lane] = 2]
  /\ UNCHANGED <<in, prefix_delta, prefix_count, prefix_area, lane_totals,
                 lane_count_totals, lane_values, lane_count_values, best_index,
                 lane_initial_total, lane_initial_slope, lane_initial_count,
                 lane_event_len, outputs>>

ReduceStep(lane) ==
  /\ pc[lane] = 2
  /\ WaitForEvents => AllLanesDoneAt(pc, 2)
  /\ IF lane = 0
     THEN /\ reduce_total' = [reduce_total EXCEPT
                  ![0] = reduce_total[0] + reduce_total[1]]
          /\ reduce_slope' = [reduce_slope EXCEPT
                  ![0] = reduce_slope[0] + reduce_slope[1]]
          /\ reduce_count' = [reduce_count EXCEPT
                  ![0] = reduce_count[0] + reduce_count[1]]
     ELSE /\ UNCHANGED <<reduce_total, reduce_slope, reduce_count>>
  /\ pc' = [pc EXCEPT ![lane] = 3]
  /\ UNCHANGED <<in, positions, deltas, prefix_delta, prefix_count, prefix_area,
                 lane_totals, lane_count_totals, lane_values, lane_count_values,
                 event_counter, best_index, lane_initial_total,
                 lane_initial_slope, lane_initial_count, lane_event_len, outputs>>

ReadReducedStep(lane) ==
  /\ pc[lane] = 3
  /\ WaitForReduce => AllLanesDoneAt(pc, 3)
  /\ lane_initial_total' = [lane_initial_total EXCEPT ![lane] = reduce_total[0]]
  /\ lane_initial_slope' = [lane_initial_slope EXCEPT ![lane] = reduce_slope[0]]
  /\ lane_initial_count' = [lane_initial_count EXCEPT ![lane] = reduce_count[0]]
  /\ lane_event_len' = [lane_event_len EXCEPT ![lane] = event_counter]
  /\ pc' = [pc EXCEPT ![lane] = 4]
  /\ UNCHANGED <<in, positions, deltas, prefix_delta, prefix_count, prefix_area,
                 lane_totals, lane_count_totals, lane_values, lane_count_values,
                 reduce_total, reduce_slope, reduce_count, event_counter,
                 best_index, outputs>>

SortStep(lane, stage) ==
  /\ pc[lane] = 4 + stage
  /\ IF stage = 0 THEN TRUE ELSE (WaitForSort => AllLanesDoneAt(pc, 4 + stage))
  /\ LET result == ApplySortRange(stage, lane, 0, positions, deltas)
     IN /\ positions' = result[1]
        /\ deltas' = result[2]
  /\ pc' = [pc EXCEPT ![lane] = 5 + stage]
  /\ UNCHANGED <<in, prefix_delta, prefix_count, prefix_area, lane_totals,
                 lane_count_totals, lane_values, lane_count_values, reduce_total,
                 reduce_slope, reduce_count, event_counter, best_index,
                 lane_initial_total, lane_initial_slope, lane_initial_count,
                 lane_event_len, outputs>>

DeltaTotalsStep(lane) ==
  /\ pc[lane] = 7
  /\ WaitForSort => AllLanesDoneAt(pc, 7)
  /\ LET base == BlockBase(lane)
         vals == LocalPrefix(deltas, base)
         cvals == LocalCountPrefix(deltas, base)
     IN /\ lane_values' = [lane_values EXCEPT ![lane] = vals]
        /\ lane_totals' = [lane_totals EXCEPT ![lane] = vals[1]]
        /\ lane_count_values' = [lane_count_values EXCEPT ![lane] = cvals]
        /\ lane_count_totals' = [lane_count_totals EXCEPT ![lane] = cvals[1]]
  /\ pc' = [pc EXCEPT ![lane] = 8]
  /\ UNCHANGED <<in, positions, deltas, prefix_delta, prefix_count, prefix_area,
                 reduce_total, reduce_slope, reduce_count, event_counter,
                 best_index, lane_initial_total, lane_initial_slope,
                 lane_initial_count, lane_event_len, outputs>>

DeltaValuesStep(lane) ==
  /\ pc[lane] = 8
  /\ WaitForDeltaTotals => AllLanesDoneAt(pc, 8)
  /\ LET base == BlockBase(lane)
         offset == OffsetFor(lane_totals, lane)
         count_offset == OffsetFor(lane_count_totals, lane)
     IN /\ prefix_delta' = WritePrefix(prefix_delta, base, lane_values[lane], offset)
        /\ prefix_count' = WritePrefix(prefix_count, base, lane_count_values[lane], count_offset)
  /\ pc' = [pc EXCEPT ![lane] = 9]
  /\ UNCHANGED <<in, positions, deltas, prefix_area, lane_totals,
                 lane_count_totals, reduce_total, reduce_slope, reduce_count,
                 event_counter, best_index, lane_initial_total,
                 lane_initial_slope, lane_initial_count, lane_event_len,
                 lane_values, lane_count_values, outputs>>

AreaTotalsStep(lane) ==
  /\ pc[lane] = 9
  /\ WaitForDeltaValues => AllLanesDoneAt(pc, 9)
  /\ LET result == AreaLocal(BlockBase(lane), lane_event_len[lane], positions,
                             prefix_delta, lane_initial_slope[lane])
     IN /\ lane_values' = [lane_values EXCEPT ![lane] = result[1]]
        /\ lane_totals' = [lane_totals EXCEPT ![lane] = result[2]]
  /\ pc' = [pc EXCEPT ![lane] = 10]
  /\ UNCHANGED <<in, positions, deltas, prefix_delta, prefix_count, prefix_area,
                 lane_count_totals, lane_count_values, reduce_total, reduce_slope,
                 reduce_count, event_counter, best_index, lane_initial_total,
                 lane_initial_slope, lane_initial_count, lane_event_len, outputs>>

AreaValuesStep(lane) ==
  /\ pc[lane] = 10
  /\ WaitForAreaTotals => AllLanesDoneAt(pc, 10)
  /\ LET base == BlockBase(lane)
         offset == OffsetFor(lane_totals, lane)
     IN prefix_area' = WritePrefix(prefix_area, base, lane_values[lane], offset)
  /\ pc' = [pc EXCEPT ![lane] = 11]
  /\ UNCHANGED <<in, positions, deltas, prefix_delta, prefix_count, lane_totals,
                 lane_count_totals, reduce_total, reduce_slope, reduce_count,
                 event_counter, best_index, lane_initial_total,
                 lane_initial_slope, lane_initial_count, lane_event_len,
                 lane_values, lane_count_values, outputs>>

BestStep(lane) ==
  /\ pc[lane] = 11
  /\ WaitForAreaValues => AllLanesDoneAt(pc, 11)
  /\ best_index' = MaxInt(best_index,
       MaxInt(BestCandidate(lane, lane), BestCandidate(lane, lane + 2)))
  /\ pc' = [pc EXCEPT ![lane] = 12]
  /\ UNCHANGED <<in, positions, deltas, prefix_delta, prefix_count, prefix_area,
                 lane_totals, lane_count_totals, lane_values, lane_count_values,
                 reduce_total, reduce_slope, reduce_count, event_counter,
                 lane_initial_total, lane_initial_slope, lane_initial_count,
                 lane_event_len, outputs>>

WriteOutputStep(lane) ==
  /\ pc[lane] = 12
  /\ WaitForBest => AllLanesDoneAt(pc, 12)
  /\ LET item == lane + 1
         lambda == LambdaFor(lane)
     IN outputs' = [outputs EXCEPT
          ![item] = Clamp(in.item[item].b + lambda * in.item[item].f, in.item[item])]
  /\ pc' = [pc EXCEPT ![lane] = 13]
  /\ UNCHANGED <<in, positions, deltas, prefix_delta, prefix_count, prefix_area,
                 lane_totals, lane_count_totals, lane_values, lane_count_values,
                 reduce_total, reduce_slope, reduce_count, event_counter,
                 best_index, lane_initial_total, lane_initial_slope,
                 lane_initial_count, lane_event_len>>

Init ==
  /\ in \in Inputs
  /\ pc = [l \in Lanes |-> 0]
  /\ positions = [s \in Slots |-> -1]
  /\ deltas = [s \in Slots |-> -1]
  /\ prefix_delta = [s \in Slots |-> -1]
  /\ prefix_count = [s \in Slots |-> -1]
  /\ prefix_area = [s \in Slots |-> -1]
  /\ lane_totals = [l \in Lanes |-> -1]
  /\ lane_count_totals = [l \in Lanes |-> -1]
  /\ lane_values = [l \in Lanes |-> [v \in 0..(ValuesPerLane - 1) |-> -1]]
  /\ lane_count_values = [l \in Lanes |-> [v \in 0..(ValuesPerLane - 1) |-> -1]]
  /\ reduce_total = [l \in Lanes |-> -1]
  /\ reduce_slope = [l \in Lanes |-> -1]
  /\ reduce_count = [l \in Lanes |-> -1]
  /\ event_counter = 0
  /\ best_index = 0
  /\ lane_initial_total = [l \in Lanes |-> -1]
  /\ lane_initial_slope = [l \in Lanes |-> -1]
  /\ lane_initial_count = [l \in Lanes |-> -1]
  /\ lane_event_len = [l \in Lanes |-> -1]
  /\ outputs = [i \in Items |-> -1]

AllDone == \A l \in Lanes : pc[l] = 13
SameAsReference == AllDone => [i \in Items |-> outputs[i]] = Reference(in)

Next ==
  \/ \E l \in Lanes : InitStep(l)
  \/ \E l \in Lanes : GenerateStep(l)
  \/ \E l \in Lanes : ReduceStep(l)
  \/ \E l \in Lanes : ReadReducedStep(l)
  \/ \E l \in Lanes, s \in 0..2 : SortStep(l, s)
  \/ \E l \in Lanes : DeltaTotalsStep(l)
  \/ \E l \in Lanes : DeltaValuesStep(l)
  \/ \E l \in Lanes : AreaTotalsStep(l)
  \/ \E l \in Lanes : AreaValuesStep(l)
  \/ \E l \in Lanes : BestStep(l)
  \/ \E l \in Lanes : WriteOutputStep(l)
  \/ (AllDone /\ UNCHANGED vars)

Spec == Init /\ [][Next]_vars
=============================================================================
