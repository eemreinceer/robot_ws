#include <gtest/gtest.h>
#include <urdf/model.h>
#include <string>

#ifndef TEST_URDF_FILE
#error "TEST_URDF_FILE macro must be defined"
#endif

class URDFKinematicsTest : public ::testing::Test {
protected:
  urdf::Model model;
  void SetUp() override {
    ASSERT_TRUE(model.initFile(TEST_URDF_FILE))
      << "Failed to parse URDF: " << TEST_URDF_FILE;
  }
};

TEST_F(URDFKinematicsTest, AllExpectedJointsExist) {
  EXPECT_NE(model.getJoint("Joint_1"), nullptr);
  EXPECT_NE(model.getJoint("Joint_2"), nullptr);
  EXPECT_NE(model.getJoint("Joint_3"), nullptr);
  EXPECT_NE(model.getJoint("Joint_4"), nullptr);
  EXPECT_NE(model.getJoint("Joint_5"), nullptr);
  EXPECT_NE(model.getJoint("Joint_6"), nullptr);
  EXPECT_NE(model.getJoint("Gripper_joint1"), nullptr);
  EXPECT_NE(model.getJoint("Gripper_joint2"), nullptr);
}

TEST_F(URDFKinematicsTest, JointLimitsMatchConfiguration) {
  // Verify URDF limits align with ros2_controllers.yaml / xacro declarations.
  auto j1 = model.getJoint("Joint_1");
  ASSERT_NE(j1, nullptr);
  EXPECT_NEAR(j1->limits->lower, -3.14, 1e-3);
  EXPECT_NEAR(j1->limits->upper,  3.14, 1e-3);

  auto j2 = model.getJoint("Joint_2");
  ASSERT_NE(j2, nullptr);
  EXPECT_NEAR(j2->limits->lower, -3.14, 1e-3);
  EXPECT_NEAR(j2->limits->upper,  3.14, 1e-3);

  auto j3 = model.getJoint("Joint_3");
  ASSERT_NE(j3, nullptr);
  EXPECT_NEAR(j3->limits->lower, -3.14, 1e-3);
  EXPECT_NEAR(j3->limits->upper,  3.14, 1e-3);

  auto j4 = model.getJoint("Joint_4");
  ASSERT_NE(j4, nullptr);
  EXPECT_NEAR(j4->limits->lower, -3.14, 1e-3);
  EXPECT_NEAR(j4->limits->upper,  3.14, 1e-3);

  auto j5 = model.getJoint("Joint_5");
  ASSERT_NE(j5, nullptr);
  EXPECT_NEAR(j5->limits->lower, -3.14, 1e-3);
  EXPECT_NEAR(j5->limits->upper,  3.14, 1e-3);

  auto j6 = model.getJoint("Joint_6");
  ASSERT_NE(j6, nullptr);
  EXPECT_NEAR(j6->limits->lower, -3.14, 1e-3);
  EXPECT_NEAR(j6->limits->upper,  3.14, 1e-3);

  auto gj1 = model.getJoint("Gripper_joint1");
  ASSERT_NE(gj1, nullptr);
  EXPECT_NEAR(gj1->limits->lower, -0.6981, 1e-4);
  EXPECT_NEAR(gj1->limits->upper,  0.0873, 1e-4);

  auto gj2 = model.getJoint("Gripper_joint2");
  ASSERT_NE(gj2, nullptr);
  EXPECT_NEAR(gj2->limits->lower, -0.6981, 1e-4);
  EXPECT_NEAR(gj2->limits->upper,  0.0873, 1e-4);
}

TEST_F(URDFKinematicsTest, BaseLinkToWorldChainExists) {
  auto base_link = model.getLink("base_link");
  ASSERT_NE(base_link, nullptr);

  auto bp_joint = model.getJoint("base_footprint_to_base_link");
  ASSERT_NE(bp_joint, nullptr);
  EXPECT_EQ(bp_joint->parent_link_name, "base_footprint");
  EXPECT_EQ(bp_joint->child_link_name,  "base_link");

  auto world_joint = model.getJoint("world_fixed");
  ASSERT_NE(world_joint, nullptr);
  EXPECT_EQ(world_joint->parent_link_name, "world");
  EXPECT_EQ(world_joint->child_link_name,  "base_footprint");
}

TEST_F(URDFKinematicsTest, CameraLinkNotInURDF) {
  // The camera is defined in the external SDF (ai_camera.sdf) and bridged
  // via a static TF publisher, so it must not appear in the robot URDF.
  EXPECT_EQ(model.getLink("camera_link"), nullptr);
  EXPECT_EQ(model.getJoint("camera_joint"), nullptr);
}

TEST_F(URDFKinematicsTest, GripperLinksAdjacentToEndEffector) {
  auto j6 = model.getJoint("Joint_6");
  ASSERT_NE(j6, nullptr);
  EXPECT_EQ(j6->child_link_name, "Link_6");

  auto gj1 = model.getJoint("Gripper_joint1");
  ASSERT_NE(gj1, nullptr);
  EXPECT_EQ(gj1->parent_link_name, "Link_6");

  auto gj2 = model.getJoint("Gripper_joint2");
  ASSERT_NE(gj2, nullptr);
  EXPECT_EQ(gj2->parent_link_name, "Link_6");
}

TEST_F(URDFKinematicsTest, SixDOFArmChain) {
  // Walk from base_link to Link_6 and count active joints.
  int active_dof = 0;
  std::string current = "base_link";
  while (current != "Link_6") {
    bool found = false;
    for (const auto &joint_pair : model.joints_) {
      const auto &joint = joint_pair.second;
      if (joint->parent_link_name == current && joint->type != urdf::Joint::FIXED) {
        active_dof++;
        current = joint->child_link_name;
        found = true;
        break;
      }
    }
    ASSERT_TRUE(found) << "Broke out of chain at link: " << current;
  }
  EXPECT_EQ(active_dof, 6);
}

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
