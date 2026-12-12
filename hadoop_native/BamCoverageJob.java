package org.genomics.hadoop;

import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.conf.Configured;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.LongWritable;
import org.apache.hadoop.io.NullWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;
import org.apache.hadoop.mapreduce.lib.reduce.LongSumReducer;
import org.apache.hadoop.util.Tool;
import org.apache.hadoop.util.ToolRunner;

/**
 * Driver class for Distributed Exact BAM Coverage Computation on Hadoop.
 * Supports --mode static (baseline HashPartitioner, no combiner) vs
 * --mode adaptive (associative LongSumReducer combiner + HeterogeneousBucketPartitioner).
 */
public class BamCoverageJob extends Configured implements Tool {

    @Override
    public int run(String[] args) throws Exception {
        if (args.length < 2) {
            System.err.println("Usage: BamCoverageJob <input SAM/BAM path> <output BedGraph dir> [--mode static|adaptive]");
            return 1;
        }

        String mode = "adaptive";
        for (int i = 2; i < args.length - 1; i++) {
            if ("--mode".equals(args[i])) {
                mode = args[i + 1].toLowerCase();
            }
        }

        Configuration conf = getConf();
        Job job = Job.getInstance(conf, "Exact BAM Coverage (" + mode.toUpperCase() + ")");
        job.setJarByClass(BamCoverageJob.class);

        job.setMapperClass(BamCoverageMapper.class);
        if (!"static".equals(mode)) {
            job.setCombinerClass(LongSumReducer.class);
            job.setPartitionerClass(HeterogeneousBucketPartitioner.class);
        }
        job.setReducerClass(BamCoverageReducer.class);

        job.setMapOutputKeyClass(Text.class);
        job.setMapOutputValueClass(LongWritable.class);

        job.setOutputKeyClass(Text.class);
        job.setOutputValueClass(NullWritable.class);

        FileInputFormat.addInputPath(job, new Path(args[0]));
        FileOutputFormat.setOutputPath(job, new Path(args[1]));

        return job.waitForCompletion(true) ? 0 : 1;
    }

    public static void main(String[] args) throws Exception {
        int res = ToolRunner.run(new Configuration(), new BamCoverageJob(), args);
        System.exit(res);
    }
}
