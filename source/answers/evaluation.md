### Decide whether the model actually improved

**The unusual customer.** Without the -2, the average rises to 1.33 and the interval runs from about 0.3 to 2.4. Zero is now outside, and a doubtful result has become a victory by removing one inconvenient row. Dropping a customer is legitimate only for a reason that was written down before the scores were seen, such as "accounts used for internal testing are excluded", and applied to every customer alike.

**A larger margin.** The verdict becomes "keep the baseline". The interval still includes zero, but all of it lies below 0.6, so a gain of sixty points has been ruled out. "Inconclusive" means the test cannot tell. "Keep the baseline" means it can: whatever gain there is, it is not the gain you asked for.

**More machines.** Five times as many machines should shrink the interval to about 1/√5 of its width, a little less than half. In our run it narrowed to between {{m:bootstrap-more-machines:low}} and {{m:bootstrap-more-machines:high}}, and the verdict changed to "{{m:bootstrap-more-machines:verdict}}". The measured lead also came down, from {{m:bootstrap-comparison:difference}} to {{m:bootstrap-more-machines:difference}}, close to what new machines show. Small tests produce large surprises in both directions.

**Twelve speakers.** Resample speakers, taking all recordings of a speaker together. Twelve groups is few, so the interval will be wide and still too narrow. Two points may be real, but this test is unlikely to show it. Twelve more speakers would help far more than six hundred more recordings from the same twelve.
