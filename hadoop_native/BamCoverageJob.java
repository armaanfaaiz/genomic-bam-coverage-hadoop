package org.genomics.hadoop;

import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.LongWritable;
import org.apache.hadoop.io.NullWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;
import org.apache.hadoop.mapreduce.lib.reduce.LongSumReducer;

/**
 * Driver class for Distributed Exact BAM Coverage Computation on Hadoop.
 * Integrates an associative LongSumReducer combiner, custom HeterogeneousBucketPartitioner,
 * and single-pass PanDepth prefix-sum reducer for exact BedGraph output.
 */
public class BamCoverageJob {

    public static void main(String[] args) throws Exception {
        if (args.length < 2) {
            System.err.println("Usage: BamCoverageJob <input SAM/BAM path> <output BedGraph dir>");
            System.exit(1);
        }

        Configuration conf = new Configuration();
        Job job = Job.getInstance(conf, "Exact BAM Coverage Computation");
        job.setJarByClass(BamCoverageJob.class);

        job.setMapperClass(BamCoverageMapper.class);
        // Associative delta summation combiner cuts intermediate network shuffle traffic
        job.setCombinerClass(LongSumReducer.class);
        job.setPartitionerClass(HeterogeneousBucketPartitioner.class);
        job.setReducerClass(BamCoverageReducer.class);

        job.setMapOutputKeyClass(Text.class);
        job.setMapOutputValueClass(LongWritable.class);

        job.setOutputKeyClass(Text.class);
        job.setOutputValueClass(NullWritable.class);

        FileInputFormat.addInputPath(job, new Path(args[0]));
        FileOutputFormat.setOutputPath(job, new Path(args[1]));

        boolean success = job.waitForCompletion(true);
        System.exit(success ? 0 : 1);
    }
}
