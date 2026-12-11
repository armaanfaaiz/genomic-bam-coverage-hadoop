package org.genomics.hadoop;

import org.apache.hadoop.io.LongWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Partitioner;

/**
 * Custom Hadoop Partitioner routing alignment boundary deltas deterministically
 * without splitting single chromosomes or assigned adaptive buckets mid-sweep.
 *
 * Key formats supported:
 *   1. "<chrom>\t<12d_pos>"         -> routes by chromosome so all positions stay contiguous
 *   2. "<bucket_id>\t<chrom>\t<pos>" -> routes directly to adaptive HLPT reducer bucket_id
 */
public class HeterogeneousBucketPartitioner extends Partitioner<Text, LongWritable> {

    @Override
    public int getPartition(Text key, LongWritable value, int numReduceTasks) {
        if (numReduceTasks <= 1) {
            return 0;
        }
        String k = key.toString();
        int firstTab = k.indexOf('\t');
        String prefix = (firstTab > 0) ? k.substring(0, firstTab).trim() : k;

        // If adaptive bucket ID prefix is numeric, route directly to target HLPT reducer
        boolean isNumeric = !prefix.isEmpty();
        for (int i = 0; i < prefix.length(); i++) {
            if (!Character.isDigit(prefix.charAt(i))) {
                isNumeric = false;
                break;
            }
        }
        if (isNumeric) {
            int bucketId = Integer.parseInt(prefix);
            return Math.floorMod(bucketId, numReduceTasks);
        }

        // Otherwise keep chromosome contiguous for exact prefix-sum sweep
        return Math.floorMod(prefix.hashCode(), numReduceTasks);
    }
}
